"""CANO-Conv: Vision-Specialized Zero-Sync Cross-Layer Neural Operator (`adamw` & `muon`).

Designed from first principles for convolutional vision architectures:
  1. ZERO CPU-GPU SYNCS INSIDE `step()`:
     - Eliminates per-step `.item()` / `.tolist()` / `torch.tensor(...)` stalls that added +70-120%
       overhead on small 6 ms/step CNNs.
     - `adamw` mode executes a single-pass multi-tensor `_foreach` decoupled AdamW across all layers.
     - `muon` mode uses branchless GPU `torch.where` guards and caches `use_normuon` / `wd_decay`
       lists only at controller refresh (every `refresh_every=50` steps).
  2. TRUE STRUCTURAL VISION ROLE TOKENS & TOPOLOGICAL DEPTH:
     - Replaces LLM-only regex layer parsing (which yielded `rel_d == 0` and all-zero role tokens
       for CNNs) with exact topological depth `idx / max(1, M-1)` and structural role indicators
       `[is_spatial_conv, is_pointwise_1x1, is_linear_2d, is_early_stem]`.
  3. DEPTHWISE-SAFE & HEAD-AWARE PARAMETER ROUTING (`partition_conv_params`):
     - Detects true depthwise convolutions (`Conv2d` with `groups > 1 and groups == in_channels`)
       via `named_modules()` and routes them safely to Fused AdamW (`aux_kind="stem_dw"`) instead of
       rank-collapsing Newton-Schulz orthogonalization (while keeping 1-channel grayscale stems like
       FashionMNIST intact).
     - Structurally isolates the final classification `nn.Linear` head (`aux_kind="head"`) and
       BatchNorm/LayerNorm/bias parameters (`aux_kind="norm"`) with 3 dedicated aux multipliers.
  4. SPATIAL-SAFE BOUNDED NORMUON & STRICT ZERO-SUM LOG-LR CONSERVATION:
     - Hidden matrix `lr_mult` satisfies `geo_mean(lr_mult) == 1.000000` identically.
     - Exact identity initialization at Gen 0 (pure AdamW or pure Muon) so ES strictly ascends.
     - Spatial-safe `tau in [0.0, 0.25]` (init ~0.001) avoids damaging 3x3 spatial filters.
  5. 100% LEAK-FREE VISION ES META-TRAINING:
     - Trains strictly on internal `train=True` splits (11/12 train vs 1/12 internal val) of
       4 official-source architectures: NiNo `Net(FM-16)`, NiNo `Net(C10-32)`,
       `torchvision.models.resnet18` (CIFAR-10 internal split), and
       `torchvision.models.mobilenet_v2` (FashionMNIST internal split).
     - ZERO contact with CIFAR-100, VGG11-BN, DenseNet-121, ShuffleNetV2, RegNet-Y-400MF,
       or ANY official test set (`train=False`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .spectral import NS5_COEFFS, batched_poly_bmm
from .utils import U_TOKEN_DIM, _inv_sig, set_seed, PROXY_VISION_SPECS, ProxyCNN
from .utils import FastBatchedMuon


def build_official_cifar_tv_model(arch: str, num_classes: int, in_channels: int = 3) -> nn.Module:
    """Build official PyTorch `torchvision.models` architecture adapted only at the input stem
    and classifier head for 28x28 / 32x32 resolution (zero custom/hand-written blocks!).
    """
    import torchvision.models as tvm

    if arch == "resnet18":
        m = tvm.resnet18(weights=None, num_classes=num_classes)
        m.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        m.maxpool = nn.Identity()
        return m
    if arch == "vgg11_bn":
        m = tvm.vgg11_bn(weights=None, num_classes=num_classes)
        if in_channels != 3:
            m.features[0] = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        # Standard official CIFAR adaptation: replace 7x7 ImageNet avgpool + 25088-in FC with 1x1 GAP + 512-in FC
        m.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        m.classifier = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(True),
            nn.Dropout(p=0.2),
            nn.Linear(512, num_classes),
        )
        return m
    if arch == "mobilenet_v2":
        m = tvm.mobilenet_v2(weights=None, num_classes=num_classes)
        m.features[0][0] = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False)
        m.features[2].conv[1][0].stride = (1, 1)
        return m
    if arch == "densenet121":
        m = tvm.densenet121(weights=None, num_classes=num_classes)
        m.features.conv0 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        m.features.pool0 = nn.Identity()
        return m
    if arch == "shufflenet_v2_x1_0":
        m = tvm.shufflenet_v2_x1_0(weights=None, num_classes=num_classes)
        m.conv1[0] = nn.Conv2d(in_channels, 24, kernel_size=3, stride=1, padding=1, bias=False)
        m.maxpool = nn.Identity()
        return m
    if arch == "regnet_y_400mf":
        m = tvm.regnet_y_400mf(weights=None, num_classes=num_classes)
        m.stem[0] = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False)
        return m
    if arch == "squeezenet1_1":
        m = tvm.squeezenet1_1(weights=None, num_classes=num_classes)
        m.features[0] = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1)
        m.features[2] = nn.Identity()
        return m
    raise ValueError(f"Unknown official torchvision arch: {arch}")


def partition_conv_params(
    model: nn.Module,
    lr: float,
    wd: float,
    route_depthwise_to_aux: bool = True,
) -> Tuple[List[Tuple[str, nn.Parameter, Dict]], List[Dict]]:
    """Structurally partition any CNN/vision model into:
      - `mat_items`: List of `(name, param, role_dict)` for main conv/linear matrices
      - `aux_groups`: List of param groups with explicit `aux_kind` in `{"stem_dw", "head", "norm"}`
    """
    # Map parameter id -> owning module for exact depthwise / classifier / conv-kernel detection
    param_to_mod: Dict[int, Tuple[str, nn.Module]] = {}
    last_linear_mod: Optional[nn.Module] = None
    n_conv_or_lin = 0
    for mod_name, mod in model.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            n_conv_or_lin += 1
        if isinstance(mod, nn.Linear):
            last_linear_mod = mod
        for _, p in mod.named_parameters(recurse=False):
            param_to_mod[id(p)] = (mod_name, mod)

    # Also detect 1x1 Conv2d final classifier (e.g., SqueezeNet)
    last_conv_classifier: Optional[nn.Module] = None
    if last_linear_mod is None:
        for _, mod in model.named_modules():
            if isinstance(mod, nn.Conv2d):
                last_conv_classifier = mod

    mat_items: List[Tuple[str, nn.Parameter, Dict]] = []
    stem_dw_params: List[nn.Parameter] = []
    head_params: List[nn.Parameter] = []
    norm_params: List[nn.Parameter] = []
    seen = set()

    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        _, mod = param_to_mod.get(id(p), ("", None))

        if p.ndim < 2:
            norm_params.append(p)
            continue

        # Classifier head detection (strictly the final Linear, or final Conv2d if no Linear exists)
        is_head = (
            (last_linear_mod is not None and mod is last_linear_mod and n_conv_or_lin > 1)
            or (last_linear_mod is None and last_conv_classifier is not None and mod is last_conv_classifier and n_conv_or_lin > 1)
        )
        if is_head:
            head_params.append(p)
            continue

        # True depthwise conv detection (`groups > 1 and groups == in_channels`)
        is_dw = isinstance(mod, nn.Conv2d) and (mod.groups > 1) and (mod.groups == mod.in_channels)
        m_dim = p.shape[0]
        n_dim = p.numel() // m_dim
        if route_depthwise_to_aux and (is_dw or min(m_dim, n_dim) < 4):
            stem_dw_params.append(p)
            continue

        is_conv = p.ndim == 4
        kH = int(p.shape[2]) if is_conv else 0
        kW = int(p.shape[3]) if is_conv else 0
        role = dict(
            is_spatial_conv=1.0 if (is_conv and (kH > 1 or kW > 1)) else 0.0,
            is_pointwise_1x1=1.0 if (is_conv and kH == 1 and kW == 1) else 0.0,
            is_linear_2d=1.0 if (p.ndim == 2) else 0.0,
            is_early_stem=0.0,
        )
        mat_items.append((name, p, role))

    # Mark first hidden matrix as early stem and compute exact topological depth
    n_mat = len(mat_items)
    if n_mat > 0:
        mat_items[0][2]["is_early_stem"] = 1.0
    for idx, (_, _, role) in enumerate(mat_items):
        role["rel_d"] = float(idx) / float(max(1, n_mat - 1))

    aux_groups: List[Dict] = []
    if stem_dw_params:
        aux_groups.append(dict(params=stem_dw_params, lr=float(lr), weight_decay=float(wd), aux_kind="stem_dw"))
    if head_params:
        aux_groups.append(dict(params=head_params, lr=float(lr), weight_decay=float(wd), aux_kind="head"))
    if norm_params:
        aux_groups.append(dict(params=norm_params, lr=float(lr), weight_decay=0.0, aux_kind="norm"))
    return mat_items, aux_groups


class CanoConvOperator(nn.Module):
    """Compact (~54k param) Vision-Specialized ReZero-Gated Cross-Layer Neural Operator."""

    def __init__(
        self,
        opt_mode: str,
        token_dim: int = U_TOKEN_DIM,
        d_model: int = 48,
        n_heads: int = 4,
        n_layers: int = 2,
        use_cross_layer_attn: bool = True,
    ):
        super().__init__()
        assert opt_mode in ("adamw", "muon")
        self.opt_mode = opt_mode
        self.token_dim = token_dim
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.use_cross_layer_attn = bool(use_cross_layer_attn)

        self.in_norm = nn.LayerNorm(token_dim)
        self.in_proj = nn.Linear(token_dim, d_model)
        self.gru = nn.GRUCell(d_model, d_model)

        if self.use_cross_layer_attn:
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 2,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
            self.per_layer_blocks = None
        else:
            self.per_layer_blocks = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.LayerNorm(d_model),
                        nn.Linear(d_model, d_model * 4),
                        nn.GELU(),
                        nn.Linear(d_model * 4, d_model),
                    )
                    for _ in range(n_layers)
                ]
            )
            self.encoder = None
        self.attn_gate = nn.Parameter(torch.tensor(0.10, dtype=torch.float32))
        self.out_norm = nn.LayerNorm(d_model)

        # 4 per-layer controls: [rel_lr_logit, beta1/beta, beta2/tau, wd_logit]
        self.head = nn.Linear(d_model, 4)
        # 3 vision aux controls: [stem_dw_lr_mult, head_lr_mult, norm_bias_lr_mult]
        self.aux_head = nn.Linear(d_model, 3)

        # EXACT IDENTITY INITIALIZATION AT GEN 0 -> Exact Baseline!
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.aux_head.weight)
        nn.init.zeros_(self.aux_head.bias)
        with torch.no_grad():
            if opt_mode == "muon":
                self.head.bias[1] = _inv_sig(0.95, 0.80, 0.985)    # beta == 0.950
                self.head.bias[2] = -6.0                           # tau  == 0.0006 (pure Muon!)
                self.aux_head.bias[0] = 0.0                        # stem_dw == 1.000
                self.aux_head.bias[1] = 0.0                        # head    == 1.000
                self.aux_head.bias[2] = 0.0                        # norm    == 1.000
            else:
                self.head.bias[1] = _inv_sig(0.90, 0.78, 0.96)     # beta1 == 0.900
                self.head.bias[2] = _inv_sig(0.999, 0.94, 0.9995)  # beta2 == 0.999 (Vision AdamW default!)
                self.aux_head.bias[0] = 0.0
                self.aux_head.bias[1] = 0.0
                self.aux_head.bias[2] = 0.0

    def forward(
        self,
        tokens: torch.Tensor,
        h_prev: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        M = tokens.shape[0]
        x = F.gelu(self.in_proj(self.in_norm(tokens)))
        if h_prev is None:
            h_prev = torch.zeros((M, self.d_model), dtype=x.dtype, device=x.device)
        h_next = self.gru(x, h_prev)

        g = torch.tanh(self.attn_gate)
        if self.use_cross_layer_attn:
            z = self.out_norm(h_next + g * self.encoder(h_next.unsqueeze(0)).squeeze(0))
        else:
            z_res = h_next
            for blk in self.per_layer_blocks:
                z_res = z_res + g * blk(z_res)
            z = self.out_norm(z_res)

        raw = self.head(z)
        a_raw = self.aux_head(z.mean(dim=0))

        if self.opt_mode == "muon":
            # STRICT ZERO-SUM LOG-LR CONSERVATION across hidden matrices (geo_mean === 1.000000!)
            r_bounded = 0.65 * torch.tanh(raw[:, 0])
            lr_mult = torch.exp(r_bounded - r_bounded.mean())
            beta = 0.80 + 0.185 * torch.sigmoid(raw[:, 1])         # [0.80, 0.985]
            tau = 0.25 * torch.sigmoid(raw[:, 2])                  # [0.00, 0.25] spatial-safe NorMuon!
            wd_mult = torch.exp(0.45 * torch.tanh(raw[:, 3]))      # [0.64, 1.57]
            aux_mult = torch.stack([
                torch.exp(0.60 * torch.tanh(a_raw[0])),            # stem_dw [0.55, 1.82]
                torch.exp(0.75 * torch.tanh(a_raw[1])),            # head    [0.47, 2.12]
                torch.exp(0.50 * torch.tanh(a_raw[2])),            # norm    [0.61, 1.65]
            ], dim=0)
            return torch.stack([lr_mult, beta, tau, wd_mult], dim=-1), aux_mult, h_next

        # AdamW mode: STRICT ZERO-SUM LOG-LR CONSERVATION across hidden matrices!
        r_bounded = 0.85 * torch.tanh(raw[:, 0])
        lr_mult = torch.exp(r_bounded - r_bounded.mean())
        beta1 = 0.78 + 0.18 * torch.sigmoid(raw[:, 1])             # [0.78, 0.96]
        beta2 = 0.94 + 0.0595 * torch.sigmoid(raw[:, 2])           # [0.94, 0.9995]
        wd_mult = torch.exp(0.60 * torch.tanh(raw[:, 3]))          # [0.55, 1.82]
        aux_mult = torch.stack([
            torch.exp(0.60 * torch.tanh(a_raw[0])),                # stem_dw [0.55, 1.82]
            torch.exp(0.75 * torch.tanh(a_raw[1])),                # head    [0.47, 2.12]
            torch.exp(0.50 * torch.tanh(a_raw[2])),                # norm    [0.61, 1.65]
        ], dim=0)
        return torch.stack([lr_mult, beta1, beta2, wd_mult], dim=-1), aux_mult, h_next

    def get_flat_params(self) -> torch.Tensor:
        return torch.cat([p.detach().reshape(-1) for p in self.parameters()])

    @torch.no_grad()
    def set_flat_params(self, flat: torch.Tensor):
        off = 0
        for p in self.parameters():
            n = p.numel()
            p.copy_(flat[off : off + n].view_as(p))
            off += n


class CanoConvOptimizer:
    """Zero-Sync High-Throughput Optimizer for `CanoConvOperator` (`adamw` or `muon`).
    ZERO `.item()` / `.tolist()` / `torch.tensor(...)` inside `step()`!
    """

    def __init__(
        self,
        model: nn.Module,
        op: CanoConvOperator,
        lr: float,
        weight_decay: float = 0.0,
        refresh_every: int = 50,
        aux_betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        device: torch.device = torch.device("cuda"),
    ):
        self.op = op.to(device).eval()
        self.opt_mode = op.opt_mode
        self.eta_max = float(lr)
        self.cur_sched_lr = float(lr)
        self.base_wd = float(weight_decay)
        self.refresh_every = max(1, int(refresh_every))
        self.aux_betas = aux_betas
        self.eps = float(eps)
        self.device = device
        self._step_idx = 0
        self.h_state: Optional[torch.Tensor] = None
        self.aux_lr_mults = [1.0, 1.0, 1.0]  # [stem_dw, head, norm]
        self.ctrl_time_s = 0.0

        mat_items, aux_groups = partition_conv_params(
            model, lr=lr, wd=weight_decay, route_depthwise_to_aux=(self.opt_mode == "muon")
        )
        self.n_matrices = len(mat_items)
        self.num_layers = max(1, self.n_matrices)

        if self.opt_mode == "adamw":
            # Single-pass multi-tensor `_foreach` decoupled AdamW across ALL params (matrices + aux)!
            self.all_params: List[nn.Parameter] = []
            self.param_kinds: List[str] = []     # "mat", "stem_dw", "head", "norm"
            self.param_mat_idx: List[int] = []
            self.param_base_wd: List[float] = []
            self.mat_meta: List[Dict] = []

            for idx, (name, p, role) in enumerate(mat_items):
                m_dim, n_dim = p.shape[0], p.numel() // p.shape[0]
                g_gen = torch.Generator(device="cpu").manual_seed(7070 + idx * 17)
                q_init = torch.randn((n_dim,), generator=g_gen, dtype=torch.float32)
                q_init = (q_init / q_init.norm().clamp_min(1e-12)).to(device=p.device)
                self.mat_meta.append(
                    dict(
                        param_pos=len(self.all_params),
                        shape=(m_dim, n_dim),
                        rel_d=role["rel_d"],
                        is_spatial_conv=role["is_spatial_conv"],
                        is_pointwise_1x1=role["is_pointwise_1x1"],
                        is_linear_2d=role["is_linear_2d"],
                        is_early_stem=role["is_early_stem"],
                        q_vec=q_init,
                        last_rel_step=-6.0,
                        last_row_cv=0.0,
                    )
                )
                self.all_params.append(p)
                self.param_kinds.append("mat")
                self.param_mat_idx.append(idx)
                self.param_base_wd.append(float(weight_decay))

            for ag in aux_groups:
                ak = ag["aux_kind"]
                awd = float(ag["weight_decay"])
                for p in ag["params"]:
                    self.all_params.append(p)
                    self.param_kinds.append(ak)
                    self.param_mat_idx.append(-1)
                    self.param_base_wd.append(awd)

            n_all = len(self.all_params)
            self.exp_avg = [torch.zeros_like(p, dtype=torch.float32) for p in self.all_params]
            self.exp_avg_sq = [torch.zeros_like(p, dtype=torch.float32) for p in self.all_params]
            self.b1_list = [float(aux_betas[0])] * n_all
            self.one_minus_b1 = [1.0 - float(aux_betas[0])] * n_all
            self.b2_list = [float(aux_betas[1])] * n_all
            self.one_minus_b2 = [1.0 - float(aux_betas[1])] * n_all
            self.lr_mult_all = [1.0] * n_all
            self.wd_mult_all = [1.0] * n_all
            self.bc1_prod = [1.0] * n_all
            self.bc2_prod = [1.0] * n_all
            self.has_any_wd = (weight_decay > 0.0)
            self.param_groups = [dict(params=self.all_params, lr=float(lr), weight_decay=float(weight_decay))]
            self.buckets = []
            self.aux_opt = None
        else:
            self.all_params = []
            self.muon_group = dict(params=[it[1] for it in mat_items], lr=float(lr), weight_decay=float(weight_decay), use_muon=True)
            buckets = defaultdict(list)
            for g_idx, (name, p, role) in enumerate(mat_items):
                m_dim, n_dim = p.shape[0], p.numel() // p.shape[0]
                buckets[(m_dim, n_dim)].append((g_idx, name, p, role))
            self.ns5_t = torch.tensor(NS5_COEFFS, dtype=torch.float32, device=device)
            self.buckets = []
            for (m_dim, n_dim), items in buckets.items():
                B = len(items)
                ps = [it[2] for it in items]
                dev, dt = ps[0].device, ps[0].dtype
                g_gen = torch.Generator(device="cpu").manual_seed(7070 + m_dim * 37 + n_dim)
                q_init = torch.randn((B, n_dim), generator=g_gen, dtype=torch.float32)
                q_init = (q_init / q_init.norm(dim=1, keepdim=True).clamp_min(1e-12)).to(device=dev)
                idx_t = torch.tensor([it[0] for it in items], dtype=torch.long, device=dev)
                self.buckets.append(
                    dict(
                        shape=(m_dim, n_dim),
                        all_2d=all(p.ndim == 2 for p in ps),
                        idx_t=idx_t,
                        params=ps,
                        buf=torch.zeros((B, m_dim, n_dim), dtype=dt, device=dev),
                        v_row=torch.zeros((B, m_dim, 1), dtype=torch.float32, device=dev),
                        q_vec=q_init,
                        ns5_coeffs=self.ns5_t.unsqueeze(0).expand(B, 5, 3).contiguous(),
                        rel_d=torch.tensor([it[3]["rel_d"] for it in items], dtype=torch.float32, device=dev),
                        is_spatial_conv=torch.tensor([it[3]["is_spatial_conv"] for it in items], dtype=torch.float32, device=dev),
                        is_pointwise_1x1=torch.tensor([it[3]["is_pointwise_1x1"] for it in items], dtype=torch.float32, device=dev),
                        is_linear_2d=torch.tensor([it[3]["is_linear_2d"] for it in items], dtype=torch.float32, device=dev),
                        is_early_stem=torch.tensor([it[3]["is_early_stem"] for it in items], dtype=torch.float32, device=dev),
                        last_rel_step=torch.full((B,), -6.0, dtype=torch.float32, device=dev),
                        last_row_cv=torch.zeros(B, dtype=torch.float32, device=dev),
                        ctrl=torch.tensor([[1.0, 0.95, 0.0, 1.0]], dtype=torch.float32, device=dev).expand(B, 4).clone(),
                        use_normuon=False,
                        wd_mult_cpu=[1.0] * B,
                    )
                )
            self.aux_opt = torch.optim.AdamW(aux_groups, betas=aux_betas, eps=eps, fused=(device.type == "cuda")) if aux_groups else None
            self.param_groups = [self.muon_group] + (list(self.aux_opt.param_groups) if self.aux_opt is not None else [])

    def set_schedule_lr(self, lr: float):
        self.cur_sched_lr = float(lr)
        if self.opt_mode == "adamw":
            self.param_groups[0]["lr"] = self.cur_sched_lr
        else:
            self.muon_group["lr"] = self.cur_sched_lr
            if self.aux_opt is not None:
                for g in self.aux_opt.param_groups:
                    g["lr"] = self.cur_sched_lr

    def zero_grad(self, set_to_none: bool = True):
        if self.opt_mode == "adamw":
            for p in self.all_params:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.zero_()
        else:
            for p in self.muon_group["params"]:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.zero_()
            if self.aux_opt is not None:
                self.aux_opt.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def _refresh_adamw(self):
        tc0 = time.perf_counter()
        if self.n_matrices == 0:
            return
        toks = torch.zeros((self.n_matrices, U_TOKEN_DIM), dtype=torch.float32, device=self.device)
        log_lr_ratio = math.log(max(self.cur_sched_lr, 1e-12) / max(self.eta_max, 1e-12))
        log_nl = math.log(float(self.num_layers)) / 5.0

        for i, meta in enumerate(self.mat_meta):
            pos = meta["param_pos"]
            p = self.all_params[pos]
            if p.grad is None:
                continue
            m_dim, n_dim = meta["shape"]
            Gf = p.grad.float().reshape(m_dim, n_dim)
            Mf = self.exp_avg[pos].reshape(m_dim, n_dim)
            m2f = self.exp_avg_sq[pos].reshape(m_dim, n_dim)
            Wf = p.data.float().reshape(m_dim, n_dim)

            g_n = float(torch.linalg.vector_norm(Gf).item())
            m_n = float(torch.linalg.vector_norm(Mf).item())
            w_n = float(torch.linalg.vector_norm(Wf).item())
            g_ns, m_ns = max(g_n, 1e-8), max(m_n, 1e-8)
            cos_gm = max(-1.0, min(1.0, float((Gf * Mf).sum().item()) / (g_ns * m_ns)))
            log_dg = math.log(min(max(float(torch.linalg.vector_norm(Gf - Mf).item()) / g_ns, 1e-4), 1e3)) if m_n > 1e-7 else 0.0
            M_u = (Mf / m_ns) if m_n > 1e-8 else (Gf / g_ns)
            u = M_u @ meta["q_vec"]
            v = M_u.T @ (u / u.norm().clamp_min(1e-8))
            v_n = float(v.norm().item())
            if v_n > 1e-7:
                meta["q_vec"] = v / v_n
            sig1 = min(max(v_n, 0.0), 1.0)
            if self._step_idx > 0:
                r_rms = m2f.mean(dim=1).sqrt()
                meta["last_row_cv"] = float((r_rms.std(unbiased=False) / r_rms.mean().clamp_min(1e-8)).item())
                approx_u = self.cur_sched_lr * self.lr_mult_all[pos] * math.sqrt(float(m_dim * n_dim))
                meta["last_rel_step"] = math.log(min(max(approx_u / max(w_n, 1e-8), 1e-10), 1.0))

            toks[i, 0] = math.log(float(m_dim) / float(n_dim))
            toks[i, 1] = math.log(float(min(m_dim, n_dim))) / 10.0
            toks[i, 2] = meta["rel_d"]
            toks[i, 3] = 1.0 - meta["rel_d"]
            toks[i, 4] = cos_gm
            toks[i, 5] = math.log(min(max(g_ns / m_ns, 1e-4), 1e4))
            toks[i, 6] = log_dg
            toks[i, 7] = math.log(min(max(w_n / math.sqrt(float(m_dim * n_dim)), 1e-5), 1e3))
            toks[i, 8] = sig1
            toks[i, 9] = min(max(meta["last_row_cv"], 0.0), 5.0)
            toks[i, 10] = min(max(meta["last_rel_step"], -12.0), 0.0)
            toks[i, 11] = log_lr_ratio
            toks[i, 12] = meta["is_spatial_conv"]
            toks[i, 13] = meta["is_pointwise_1x1"]
            toks[i, 14] = meta["is_linear_2d"]
            toks[i, 15] = meta["is_early_stem"]
            toks[i, 16] = 0.0
            toks[i, 17] = log_nl

        layer_ctrl, aux_mult, h_next = self.op(toks, self.h_state)
        self.h_state = h_next.detach()
        ctrl_cpu = layer_ctrl.detach().cpu().tolist()
        self.aux_lr_mults = [float(v) for v in aux_mult.detach().cpu().tolist()]

        for pos, kind in enumerate(self.param_kinds):
            if kind == "mat":
                lm, b1, b2, wdm = ctrl_cpu[self.param_mat_idx[pos]]
                self.lr_mult_all[pos] = float(lm)
                self.b1_list[pos] = float(b1)
                self.one_minus_b1[pos] = 1.0 - float(b1)
                self.b2_list[pos] = float(b2)
                self.one_minus_b2[pos] = 1.0 - float(b2)
                self.wd_mult_all[pos] = float(wdm)
            elif kind == "stem_dw":
                self.lr_mult_all[pos] = self.aux_lr_mults[0]
            elif kind == "head":
                self.lr_mult_all[pos] = self.aux_lr_mults[1]
            else:
                self.lr_mult_all[pos] = self.aux_lr_mults[2]
        self.ctrl_time_s += time.perf_counter() - tc0

    @torch.no_grad()
    def _refresh_muon(self, G_stacks, lr: float):
        tc0 = time.perf_counter()
        if self.n_matrices == 0:
            return
        all_tokens = torch.zeros((self.n_matrices, U_TOKEN_DIM), dtype=torch.float32, device=self.device)
        log_lr_ratio = math.log(max(lr, 1e-12) / max(self.eta_max, 1e-12))
        log_nl = math.log(float(self.num_layers)) / 5.0

        for bkt, G_stack in zip(self.buckets, G_stacks):
            if G_stack is None:
                continue
            m_dim, n_dim = bkt["shape"]
            B, dev = G_stack.shape[0], G_stack.device
            Gf = G_stack.float()
            Mf = bkt["buf"].float()
            Wf = torch.stack([p.data.reshape(m_dim, n_dim) for p in bkt["params"]], dim=0).float()
            g_n = torch.linalg.vector_norm(Gf.reshape(B, -1), dim=1).clamp_min(1e-8)
            m_n = torch.linalg.vector_norm(Mf.reshape(B, -1), dim=1).clamp_min(1e-8)
            w_n = torch.linalg.vector_norm(Wf.reshape(B, -1), dim=1).clamp_min(1e-8)
            cos_gm = ((Gf * Mf).reshape(B, -1).sum(dim=1) / (g_n * m_n)).clamp(-1.0, 1.0)
            d_n = torch.linalg.vector_norm((Gf - Mf).reshape(B, -1), dim=1)
            log_dg = torch.where(m_n > 1e-7, torch.log((d_n / g_n).clamp(1e-4, 1e3)), torch.zeros(B, dtype=torch.float32, device=dev))
            M_u = torch.where((m_n > 1e-7).view(B, 1, 1), Mf / m_n.view(B, 1, 1), Gf / g_n.view(B, 1, 1))
            q = bkt["q_vec"]
            u = torch.bmm(M_u, q.unsqueeze(-1)).squeeze(-1)
            u_hat = u / torch.linalg.vector_norm(u, dim=1, keepdim=True).clamp_min(1e-8)
            v = torch.bmm(M_u.transpose(1, 2), u_hat.unsqueeze(-1)).squeeze(-1)
            v_n = torch.linalg.vector_norm(v, dim=1)
            bkt["q_vec"] = torch.where((v_n > 1e-7).unsqueeze(-1), v / v_n.unsqueeze(-1).clamp_min(1e-8), q)

            toks = torch.zeros((B, U_TOKEN_DIM), dtype=torch.float32, device=dev)
            toks[:, 0] = math.log(float(m_dim) / float(n_dim))
            toks[:, 1] = math.log(float(min(m_dim, n_dim))) / 10.0
            toks[:, 2] = bkt["rel_d"]
            toks[:, 3] = 1.0 - bkt["rel_d"]
            toks[:, 4] = cos_gm
            toks[:, 5] = torch.log((g_n / m_n).clamp(1e-4, 1e4))
            toks[:, 6] = log_dg
            toks[:, 7] = torch.log((w_n / math.sqrt(float(m_dim * n_dim))).clamp(1e-5, 1e3))
            toks[:, 8] = v_n.clamp(0.0, 1.0)
            toks[:, 9] = bkt["last_row_cv"].clamp(0.0, 5.0)
            toks[:, 10] = bkt["last_rel_step"].clamp(-12.0, 0.0)
            toks[:, 11] = log_lr_ratio
            toks[:, 12] = bkt["is_spatial_conv"]
            toks[:, 13] = bkt["is_pointwise_1x1"]
            toks[:, 14] = bkt["is_linear_2d"]
            toks[:, 15] = bkt["is_early_stem"]
            toks[:, 16] = 1.0
            toks[:, 17] = log_nl
            all_tokens.index_copy_(0, bkt["idx_t"], toks)

        layer_ctrl, aux_mult, h_next = self.op(all_tokens, self.h_state)
        self.h_state = h_next.detach()
        self.aux_lr_mults = [float(v) for v in aux_mult.detach().cpu().tolist()]
        for bkt in self.buckets:
            c = layer_ctrl.index_select(0, bkt["idx_t"]).detach()
            bkt["ctrl"] = c
            bkt["use_normuon"] = bool(float(c[:, 2].max().item()) > 0.01)
            bkt["wd_mult_cpu"] = [float(v) for v in c[:, 3].cpu().tolist()]
        self.ctrl_time_s += time.perf_counter() - tc0

    @torch.no_grad()
    def step(self):
        do_refresh = (self._step_idx == 0) or (self._step_idx % self.refresh_every == 0)
        if self.opt_mode == "adamw":
            if do_refresh:
                self._refresh_adamw()
            self._step_idx += 1

            # Single-pass multi-tensor `_foreach` decoupled AdamW (ZERO GPU-CPU syncs!)
            active_idx = [i for i, p in enumerate(self.all_params) if p.grad is not None]
            if not active_idx:
                return
            ps = [self.all_params[i] for i in active_idx]
            gs = [self.all_params[i].grad.float() for i in active_idx]
            m1s = [self.exp_avg[i] for i in active_idx]
            m2s = [self.exp_avg_sq[i] for i in active_idx]

            b1s, omb1s, b2s, omb2s = [], [], [], []
            inv_s_bc2, neg_ss, wd_decays = [], [], []
            lr_cur = self.cur_sched_lr
            for i in active_idx:
                b1 = self.b1_list[i]
                b2 = self.b2_list[i]
                self.bc1_prod[i] *= b1
                self.bc2_prod[i] *= b2
                bc1 = max(1e-12, 1.0 - self.bc1_prod[i])
                bc2 = max(1e-12, 1.0 - self.bc2_prod[i])
                b1s.append(b1)
                omb1s.append(self.one_minus_b1[i])
                b2s.append(b2)
                omb2s.append(self.one_minus_b2[i])
                inv_s_bc2.append(1.0 / math.sqrt(bc2))
                lr_i = lr_cur * self.lr_mult_all[i]
                neg_ss.append(-lr_i / bc1)
                if self.has_any_wd:
                    wd_i = self.param_base_wd[i] * self.wd_mult_all[i]
                    wd_decays.append(1.0 - lr_i * wd_i)

            torch._foreach_mul_(m1s, b1s)
            torch._foreach_add_(m1s, torch._foreach_mul(gs, omb1s))
            torch._foreach_mul_(m2s, b2s)
            g2 = torch._foreach_mul(gs, gs)
            torch._foreach_add_(m2s, torch._foreach_mul(g2, omb2s))

            denom = torch._foreach_sqrt(m2s)
            torch._foreach_mul_(denom, inv_s_bc2)
            torch._foreach_add_(denom, self.eps)
            upd = torch._foreach_div(m1s, denom)
            torch._foreach_mul_(upd, neg_ss)

            if self.has_any_wd:
                torch._foreach_mul_(ps, wd_decays)
            # Match parameter dtype cleanly if mixed precision params exist
            if ps[0].dtype == torch.float32:
                torch._foreach_add_(ps, upd)
            else:
                for p, u in zip(ps, upd):
                    p.data.add_(u.to(dtype=p.dtype))
            return

        # MUON MODE: ZERO `.item()` / `.tolist()` inside `step()`!
        lr, wd = self.muon_group["lr"], self.muon_group["weight_decay"]
        self._step_idx += 1
        t_step = self._step_idx
        G_stacks, has_all_flags = [], []
        for bkt in self.buckets:
            ps = bkt["params"]
            has_all = all(p.grad is not None for p in ps)
            has_all_flags.append(has_all)
            if (not has_all) and all(p.grad is None for p in ps):
                G_stacks.append(None)
                continue
            m_dim, n_dim = bkt["shape"]
            if has_all:
                G_stacks.append(torch.stack([p.grad.reshape(m_dim, n_dim) for p in ps], dim=0))
            else:
                G_stacks.append(
                    torch.stack(
                        [(p.grad.reshape(m_dim, n_dim) if p.grad is not None else torch.zeros((m_dim, n_dim), dtype=p.dtype, device=p.device)) for p in ps],
                        dim=0,
                    )
                )

        if do_refresh:
            self._refresh_muon(G_stacks, lr)

        for bkt, G_stack, has_all in zip(self.buckets, G_stacks, has_all_flags):
            if G_stack is None:
                continue
            ps = bkt["params"]
            m_dim, n_dim = bkt["shape"]
            r_dim, B = min(m_dim, n_dim), len(ps)
            ctrl = bkt["ctrl"]
            lr_mult = ctrl[:, 0]
            beta_v = ctrl[:, 1].view(B, 1, 1).to(dtype=G_stack.dtype)
            tau_v = ctrl[:, 2].view(B, 1, 1)

            buf = bkt["buf"]
            buf.mul_(beta_v).add_(G_stack * (1.0 - beta_v))
            N_stack = G_stack.lerp(buf, beta_v)

            # Use FP32 NS5 on small CNN matrices (tiny cost, ZERO numerical instability, ZERO `.item()` fallback sync!)
            ns_dtype = torch.float32 if (m_dim * n_dim <= 65536) else None
            X_out, raw_norms = batched_poly_bmm(N_stack, bkt["ns5_coeffs"], compute_dtype=ns_dtype)
            out_norms = torch.linalg.vector_norm(X_out.float().reshape(B, -1), dim=1)
            # Branchless GPU finiteness + amplitude guard (ZERO `.item()` sync!)
            valid = torch.isfinite(out_norms) & (out_norms <= math.sqrt(float(r_dim)) * 1.60)
            X_out = torch.where(valid.view(B, 1, 1), X_out, torch.zeros_like(X_out))

            if bkt["use_normuon"]:
                Xf = X_out.float()
                row_ms = (Xf * Xf).mean(dim=2, keepdim=True)
                v_row = bkt["v_row"]
                v_row.mul_(0.95).add_(row_ms, alpha=0.05)
                v_hat = v_row / (1.0 - (0.95 ** t_step))
                Xn = Xf / (v_hat.clamp_min(1e-12).pow(0.5 * tau_v) + 1e-8)
                new_n = torch.linalg.vector_norm(Xn.reshape(B, -1), dim=1).clamp_min(1e-8)
                X_out = (Xn * (out_norms.clamp_max(math.sqrt(float(r_dim)) * 1.60) / new_n).view(B, 1, 1)).to(dtype=X_out.dtype)
                if do_refresh:
                    r_rms = v_hat.sqrt().squeeze(-1)
                    bkt["last_row_cv"] = r_rms.std(dim=1, unbiased=False) / r_rms.mean(dim=1).clamp_min(1e-8)

            base_scale = lr * 0.2 * math.sqrt(float(max(m_dim, n_dim)))
            step_scales = base_scale * lr_mult
            if do_refresh:
                w_norms = torch.stack(torch._foreach_norm([p.data for p in ps])).float().clamp_min(1e-8)
                bkt["last_rel_step"] = torch.log(((out_norms * step_scales) / w_norms).clamp(1e-10, 1.0))
            X_scaled = X_out * (-step_scales).view(B, 1, 1).to(dtype=X_out.dtype)

            if has_all and bkt["all_2d"]:
                if wd != 0.0:
                    torch._foreach_mul_(ps, [1.0 - lr * wd * wdm for wdm in bkt["wd_mult_cpu"]])
                torch._foreach_add_(ps, list(X_scaled.unbind(0)))
            else:
                if wd != 0.0:
                    if has_all:
                        torch._foreach_mul_(ps, [1.0 - lr * wd * wdm for wdm in bkt["wd_mult_cpu"]])
                    else:
                        for p, wdm in zip(ps, bkt["wd_mult_cpu"]):
                            if p.grad is not None:
                                p.data.mul_(1.0 - lr * wd * wdm)
                for idx_p, p in enumerate(ps):
                    if p.grad is not None:
                        p.data.add_(X_scaled[idx_p].reshape(p.shape))

        if self.aux_opt is not None:
            saved_aux_lrs = [g["lr"] for g in self.aux_opt.param_groups]
            for g, alr in zip(self.aux_opt.param_groups, saved_aux_lrs):
                ak = g.get("aux_kind", "norm")
                m_g = self.aux_lr_mults[0] if ak == "stem_dw" else (self.aux_lr_mults[1] if ak == "head" else self.aux_lr_mults[2])
                g["lr"] = alr * m_g
            self.aux_opt.step()
            for g, alr in zip(self.aux_opt.param_groups, saved_aux_lrs):
                g["lr"] = alr


# ---------------------------------------------------------------------------
# Strictly Leak-Free Vision Meta-Training Pool (train=True ONLY, 11/12 vs 1/12)
# ---------------------------------------------------------------------------

def _load_leakfree_conv_pool(vision_root: str, device: torch.device) -> Dict[str, Tuple]:
    """Load FashionMNIST & CIFAR-10 strictly from `train=True` ONLY (11/12 train, 1/12 internal val).
    Official test sets (`train=False`) are NEVER loaded or touched!
    """
    from torchvision import datasets, transforms
    vis_tasks = PROXY_VISION_SPECS
    pool = {}
    for ds_key, spec_key in [("FashionMNIST", "FM-16"), ("CIFAR10", "C10-32")]:
        spec = vis_tasks[spec_key]
        tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(*spec["norm"])])
        cls = getattr(datasets, ds_key)
        ds_tr = cls(vision_root, train=True, download=False, transform=tf)
        n_all = len(ds_tr)
        n_tr = n_all - n_all // 12
        xs, ys = [], []
        for xb, yb in torch.utils.data.DataLoader(ds_tr, batch_size=2048, shuffle=False, num_workers=0):
            xs.append(xb)
            ys.append(yb)
        X = torch.cat(xs, dim=0)
        Y = torch.cat(ys, dim=0)
        pool[ds_key] = (
            X[:n_tr].to(device),
            Y[:n_tr].to(device),
            X[n_tr:].to(device),
            Y[n_tr:].to(device),
        )
        print(f"[LeakFree-Conv] {ds_key} (train=True ONLY): meta_train={n_tr}, meta_val={n_all - n_tr} (test UNTOUCHED)", flush=True)
    return pool


def build_conv_meta_tasks(opt_mode: str) -> List[Dict]:
    # 4 diverse official-source architectures: NiNo Net (FM-16, C10-32), torchvision resnet18, torchvision mobilenet_v2
    if opt_mode == "muon":
        return [
            dict(name="nino_fm16",   kind="nino_net", vis_key="FM-16",  ds="FashionMNIST", in_ch=1, nc=10, bs=128, lr=6e-3, wd=0.0,  warmup=20, steps=600),
            dict(name="nino_c10_32", kind="nino_net", vis_key="C10-32", ds="CIFAR10",      in_ch=3, nc=10, bs=128, lr=3e-3, wd=0.0,  warmup=20, steps=600),
            dict(name="tv_resnet18", kind="tv",       arch="resnet18",  ds="CIFAR10",      in_ch=3, nc=10, bs=128, lr=1.5e-3, wd=1e-4, warmup=20, steps=450),
            dict(name="tv_mobnetv2", kind="tv",       arch="mobilenet_v2", ds="FashionMNIST", in_ch=1, nc=10, bs=128, lr=1.5e-3, wd=1e-4, warmup=20, steps=450),
        ]
    return [
        dict(name="nino_fm16",   kind="nino_net", vis_key="FM-16",  ds="FashionMNIST", in_ch=1, nc=10, bs=128, lr=6e-3, wd=0.0,  warmup=20, steps=600),
        dict(name="nino_c10_32", kind="nino_net", vis_key="C10-32", ds="CIFAR10",      in_ch=3, nc=10, bs=128, lr=3e-3, wd=0.0,  warmup=20, steps=600),
        dict(name="tv_resnet18", kind="tv",       arch="resnet18",  ds="CIFAR10",      in_ch=3, nc=10, bs=128, lr=1.5e-3, wd=1e-4, warmup=20, steps=450),
        dict(name="tv_mobnetv2", kind="tv",       arch="mobilenet_v2", ds="FashionMNIST", in_ch=1, nc=10, bs=128, lr=1.5e-3, wd=1e-4, warmup=20, steps=450),
    ]


def _build_conv_proxy(cfg: Dict, device: torch.device) -> nn.Module:
    if cfg["kind"] == "nino_net":
        spec = PROXY_VISION_SPECS[cfg["vis_key"]]
        return ProxyCNN(**spec["net_args"]).to(device)
    return build_official_cifar_tv_model(cfg["arch"], num_classes=cfg["nc"], in_channels=cfg["in_ch"]).to(device)


def _eval_conv_rollout(
    op_flat: Optional[torch.Tensor],
    op_kwargs: Dict,
    cfg: Dict,
    seed: int,
    pool: Dict[str, Tuple],
    device: torch.device,
) -> float:
    set_seed(seed)
    model = _build_conv_proxy(cfg, device)
    lr, wd, steps, warmup, bs = cfg["lr"], cfg["wd"], cfg["steps"], cfg["warmup"], cfg["bs"]
    opt_mode = op_kwargs["opt_mode"]

    if op_flat is None:
        if opt_mode == "muon":
            mat_items, aux_groups = partition_conv_params(model, lr=lr, wd=wd, route_depthwise_to_aux=True)
            muon_named = [(n, p) for n, p, _ in mat_items]
            opt = FastBatchedMuon(muon_named, aux_groups, lr=lr, weight_decay=wd, device=device)
        else:
            decay, nodecay, seen = [], [], set()
            for _, p in model.named_parameters():
                if not p.requires_grad or id(p) in seen:
                    continue
                seen.add(id(p))
                (decay if p.ndim >= 2 else nodecay).append(p)
            opt = torch.optim.AdamW(
                [dict(params=decay, lr=lr, weight_decay=wd), dict(params=nodecay, lr=lr, weight_decay=0.0)],
                betas=(0.9, 0.999),
                fused=(device.type == "cuda"),
            )
    else:
        op = CanoConvOperator(**op_kwargs).to(device)
        op.set_flat_params(op_flat.to(device))
        opt = CanoConvOptimizer(
            model, op, lr=lr, weight_decay=wd, refresh_every=50, aux_betas=(0.9, 0.999), device=device
        )

    X_tr, Y_tr, X_va, Y_va = pool[cfg["ds"]]
    n_tr = len(X_tr)
    gen = torch.Generator(device=device).manual_seed(seed + 1337)
    mid_step = steps // 2
    mid_loss = None
    model.train()

    @torch.no_grad()
    def _val_loss() -> float:
        model.eval()
        tot, cnt = 0.0, 0
        for s in range(0, len(X_va), 512):
            xb, yb = X_va[s : s + 512], Y_va[s : s + 512]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(cfg["kind"] == "tv")):
                logits = model(xb)
            tot += float(F.cross_entropy(logits.float(), yb, reduction="sum").item())
            cnt += yb.numel()
        model.train()
        return tot / max(1, cnt)

    for step in range(1, steps + 1):
        if cfg["kind"] == "tv":
            if step <= warmup:
                clr = lr * (step / max(1, warmup))
            else:
                prog = (step - warmup) / max(1, steps - warmup)
                clr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            if hasattr(opt, "set_schedule_lr"):
                opt.set_schedule_lr(clr)
            else:
                for g in opt.param_groups:
                    g["lr"] = clr

        idx = torch.randint(0, n_tr, (bs,), generator=gen, device=device)
        xb, yb = X_tr[idx], Y_tr[idx]
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(cfg["kind"] == "tv")):
            loss = F.cross_entropy(model(xb), yb)
        if not torch.isfinite(loss):
            return 10.0
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(gn):
            opt.step()
        if step == mid_step:
            mid_loss = _val_loss()

    final_loss = _val_loss()
    if mid_loss is None:
        mid_loss = final_loss
    if (not math.isfinite(mid_loss)) or (not math.isfinite(final_loss)):
        return 10.0
    # Optimize BOTH mid-training convergence speed (45%) AND final validation loss (55%)!
    return 0.45 * mid_loss + 0.55 * final_loss


def train_conv(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.makedirs(args.out_dir, exist_ok=True)

    pool = _load_leakfree_conv_pool(args.vision_root, device)
    tasks = build_conv_meta_tasks(args.opt_mode)

    op_kwargs = dict(
        opt_mode=args.opt_mode,
        token_dim=U_TOKEN_DIM,
        d_model=args.d_model,
        n_heads=4,
        n_layers=2,
        use_cross_layer_attn=True,
    )
    set_seed(args.seed)
    op = CanoConvOperator(**op_kwargs).to(device)
    theta = op.get_flat_params().clone()
    n_params = theta.numel()
    tag = f"cano_conv_{args.opt_mode}"
    print(f"[{tag}] params={n_params:,}, gens={args.gens}, pairs={args.pairs}, sigma={args.sigma}, lr={args.es_lr}, tasks={[t['name'] for t in tasks]}", flush=True)

    # Fixed validation seeds for tracking true relative improvement over baseline
    base_eval = {}
    for ti, cfg in enumerate(tasks):
        bl = _eval_conv_rollout(None, op_kwargs, cfg, 9100 + ti * 13, pool, device)
        base_eval[cfg["name"]] = bl
        print(f"  [BASE {cfg['name']}] composite_val_loss={bl:.4f}", flush=True)

    m_es = torch.zeros_like(theta)
    v_es = torch.zeros_like(theta)
    rng_es = np.random.default_rng(args.seed)
    best_rel = -1e9
    best_theta = theta.clone()
    history = []
    t_start = time.time()

    def _eval_center(th: torch.Tensor) -> Tuple[float, Dict[str, float]]:
        rels, detail = [], {}
        for ti, cfg in enumerate(tasks):
            vl = _eval_conv_rollout(th, op_kwargs, cfg, 9100 + ti * 13, pool, device)
            bl = base_eval[cfg["name"]]
            rel = (bl - vl) / max(bl, 1e-6)
            rels.append(rel)
            detail[cfg["name"]] = round(rel * 100.0, 2)
        return float(np.mean(rels)), detail

    init_rel, init_det = _eval_center(theta)
    best_rel = init_rel
    print(f"[Gen  0/{args.gens}] init_rel={init_rel*100:+.2f}% detail={init_det}", flush=True)

    for gen in range(1, args.gens + 1):
        # Sample 2 tasks per generation (rotating across all 4 diverse CNNs)
        t_idxs = [(2 * (gen - 1) + k) % len(tasks) for k in range(2)]
        gen_tasks = [tasks[i] for i in t_idxs]
        gen_seeds = [int(rng_es.integers(1000, 90000)) for _ in gen_tasks]
        base_gen = [_eval_conv_rollout(None, op_kwargs, c, s, pool, device) for c, s in zip(gen_tasks, gen_seeds)]

        eps_list, fit_pos, fit_neg = [], [], []
        for p_idx in range(args.pairs):
            g_torch = torch.Generator(device=device).manual_seed(args.seed * 10000 + gen * 100 + p_idx)
            eps = torch.randn(n_params, generator=g_torch, device=device, dtype=torch.float32)
            eps_list.append(eps)
            for sign, bucket in ((+1.0, fit_pos), (-1.0, fit_neg)):
                cand = theta + sign * args.sigma * eps
                rels = []
                for c, s, bl in zip(gen_tasks, gen_seeds, base_gen):
                    vl = _eval_conv_rollout(cand, op_kwargs, c, s, pool, device)
                    rels.append(max(-0.5, min(0.5, (bl - vl) / max(bl, 1e-6))))
                bucket.append(float(np.mean(rels)))

        # Antithetic rank-free centered ES gradient
        adv = np.array(fit_pos) - np.array(fit_neg)
        std_adv = float(np.std(adv)) + 1e-6
        grad = torch.zeros_like(theta)
        for eps, a in zip(eps_list, adv):
            grad.add_(eps, alpha=float(a) / (2.0 * args.pairs * args.sigma * std_adv))

        # Adam ascent update on theta
        m_es.mul_(0.9).add_(grad, alpha=0.1)
        v_es.mul_(0.999).addcmul_(grad, grad, value=0.001)
        m_hat = m_es / (1.0 - 0.9 ** gen)
        v_hat = v_es / (1.0 - 0.999 ** gen)
        theta.addcdiv_(m_hat, v_hat.sqrt().add_(1e-8), value=args.es_lr)

        if gen % args.eval_every == 0 or gen == args.gens:
            cur_rel, cur_det = _eval_center(theta)
            is_best = cur_rel > best_rel
            if is_best:
                best_rel = cur_rel
                best_theta = theta.clone()
                op.set_flat_params(best_theta)
                ckpt_fp = os.path.join(args.out_dir, f"{tag}.pt")
                torch.save(
                    dict(
                        op_kwargs=op_kwargs,
                        state_dict=op.state_dict(),
                        best_rel_pct=round(best_rel * 100.0, 3),
                        detail=cur_det,
                        gen=gen,
                        leakfree_train_only=True,
                    ),
                    ckpt_fp,
                )
            dt_m = (time.time() - t_start) / 60.0
            history.append(dict(gen=gen, eval_rel_pct=round(cur_rel * 100.0, 3), best_rel_pct=round(best_rel * 100.0, 3), detail=cur_det, elapsed_min=round(dt_m, 2)))
            print(f"[{tag}] Gen {gen:2d}/{args.gens} eval_rel={cur_rel*100:+.2f}% best={best_rel*100:+.2f}% {'*BEST*' if is_best else ''} detail={cur_det} elapsed={dt_m:.1f}m", flush=True)

    # Save final summary
    ckpt_fp = os.path.join(args.out_dir, f"{tag}.pt")
    if not os.path.exists(ckpt_fp):
        op.set_flat_params(best_theta)
        torch.save(dict(op_kwargs=op_kwargs, state_dict=op.state_dict(), best_rel_pct=round(best_rel * 100.0, 3), leakfree_train_only=True), ckpt_fp)
    with open(os.path.join(args.out_dir, f"{tag}_history.json"), "w", encoding="utf-8") as f:
        json.dump(dict(tag=tag, n_params=n_params, best_rel_pct=round(best_rel * 100.0, 3), base_eval=base_eval, history=history), f, indent=2)
    print(f"DONE {tag}: best_rel={best_rel*100:+.2f}% saved -> {ckpt_fp}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opt-mode", choices=["adamw", "muon"], required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--vision-root", default="data")
    ap.add_argument("--d-model", type=int, default=48)
    ap.add_argument("--gens", type=int, default=30)
    ap.add_argument("--pairs", type=int, default=8)
    ap.add_argument("--sigma", type=float, default=0.04)
    ap.add_argument("--es-lr", type=float, default=0.025)
    ap.add_argument("--eval-every", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()
    train_conv(args)


if __name__ == "__main__":
    main()

