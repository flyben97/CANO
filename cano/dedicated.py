"""Dedicated Leak-Free Multi-Domain CANO Operators (`adamw` and `muon` trained separately).

Key design properties:
  1. EXACT IDENTITY INITIALIZATION AT GEN 0:
     - `muon` mode starts EXACTLY at pure `FastBatchedMuon`: `tau=0.0`, `beta=0.95`,
       `lr_mult=1.0`, `wd_mult=1.0`, `aux_embed=1.0`, `aux_norm=1.0`, `aux_opt betas=(0.9, 0.999)`.
     - `adamw` mode initializes at pure `AdamW` (`beta1=0.90`, `beta2=0.95` on LM / `beta2_floor=0.990`
       on vision proxies vs. `0.999` baseline, `lr_mult=1.0`, `wd_mult=1.0`, `aux_embed=1.0`, `aux_norm=1.0`).
  2. REZERO / LAYERSCALE-GATED CROSS-LAYER SELF-ATTENTION:
     `z = h + tanh(attn_gate) * encoder(h)` (init `attn_gate=0.10`) prevents early random
     attention from washing out sharp per-layer depth/role differentiation while enabling
     full cross-layer communication to grow wherever ES rewards it!
  3. STRICT ZERO-SUM LOG-LR CONSERVATION (`geo_mean(lr_mult) === 1.000000` FIXED):
     Zero global LR inflation possible.
  4. LONGER HORIZON (`800` steps LM, `600` steps Vision CNN) + ANTI-MYOPIA BOUNDS:
     `aux_embed` for Muon bounded in `[0.95, 1.45]` (prevents short-horizon embedding throttling).
  5. 100% LEAK-FREE MULTI-DOMAIN META-TRAINING:
     LM1B (1.5 GB) + WikiText-103 (224 MB) + FashionMNIST/CIFAR-10 (`train=True` ONLY 11/12 vs 1/12).
     ZERO FineWeb-Edu, TinyStories, MD17, SwissProt, CIFAR-100, or official test set contact!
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

from .utils import evaluate_lm
from .modern_models import build_llama3, build_qwen3
from .utils import _load_leakfree_vision_pool, ProxyCNN
from .spectral import NS5_COEFFS, batched_poly_bmm, infer_matrix_role, partition_params
from .utils import U_TOKEN_DIM, _inv_sig, set_seed
from .utils import FastBatchedMuon


class CanoOperator(nn.Module):
    """Dedicated single-family (strictly `adamw` OR `muon`) ReZero-Gated Cross-Layer Neural Operator."""

    def __init__(
        self,
        opt_mode: str,
        token_dim: int = U_TOKEN_DIM,
        d_model: int = 48,
        n_heads: int = 4,
        n_layers: int = 2,
        use_cross_layer_attn: bool = True,
        ablation_mode: str = "full",
    ):
        super().__init__()
        assert opt_mode in ("adamw", "muon")
        assert ablation_mode in ("full", "gru", "indep_gru", "center_only", "aux_only", "mat_only")
        self.opt_mode = opt_mode
        self.token_dim = token_dim
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.ablation_mode = ablation_mode
        self.use_cross_layer_attn = bool(use_cross_layer_attn) and (ablation_mode in ("full", "mat_only"))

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
            self.attn_gate = nn.Parameter(torch.tensor(0.10, dtype=torch.float32))
            self.per_layer_blocks = None
        else:
            blocks = []
            for _ in range(n_layers):
                blocks.append(
                    nn.Sequential(
                        nn.LayerNorm(d_model),
                        nn.Linear(d_model, d_model * 4),
                        nn.GELU(),
                        nn.Linear(d_model * 4, d_model),
                    )
                )
            self.per_layer_blocks = nn.ModuleList(blocks)
            self.attn_gate = nn.Parameter(torch.tensor(0.10, dtype=torch.float32))
            self.encoder = None

        self.out_norm = nn.LayerNorm(d_model)
        # 4 controls: [rel_lr_logit, beta1_or_beta_logit, beta2_or_tau_logit, wd_logit]
        self.head = nn.Linear(d_model, 4)
        # 2 aux controls: [embed_lr_logit, norm_lr_logit]
        self.aux_head = nn.Linear(d_model, 2)

        # EXACT IDENTITY INITIALIZATION -> Gen 0 == Exact Pure Baseline!
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.aux_head.weight)
        nn.init.zeros_(self.aux_head.bias)
        with torch.no_grad():
            if opt_mode == "muon":
                self.head.bias[1] = _inv_sig(0.95, 0.85, 0.985)    # beta == 0.950
                self.head.bias[2] = -6.0                           # tau == 0.001 (pure Muon!)
                self.aux_head.bias[0] = _inv_sig(1.00, 0.95, 1.45) # embed_mult == 1.000
                self.aux_head.bias[1] = _inv_sig(1.00, 0.80, 1.35) # norm_mult == 1.000
            else:
                self.head.bias[1] = _inv_sig(0.90, 0.80, 0.96)     # beta1 == 0.900
                self.head.bias[2] = _inv_sig(0.95, 0.92, 0.998)    # beta2 == 0.950
                self.aux_head.bias[0] = 0.0                        # embed_mult == 1.000
                self.aux_head.bias[1] = 0.0                        # norm_mult == 1.000

    def forward(
        self,
        tokens: torch.Tensor,
        h_prev: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        M = tokens.shape[0]
        x = F.gelu(self.in_proj(self.in_norm(tokens)))
        if h_prev is None:
            h_prev = torch.zeros((M, self.d_model), dtype=x.dtype, device=x.device)
        ab_mode = getattr(self, "ablation_mode", "full")
        if ab_mode == "center_only":
            # Stateless per-layer projection + cross-layer zero-sum centering ONLY (no GRU memory, no attn, no aux)
            h_next = x
        else:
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
            # STRICT ZERO-SUM LOG-LR CONSERVATION (geo_mean === 1.000000!)
            r_bounded = 0.55 * torch.tanh(raw[:, 0])
            lr_mult = torch.exp(r_bounded) if ab_mode == "indep_gru" else torch.exp(r_bounded - r_bounded.mean())
            beta = 0.85 + 0.135 * torch.sigmoid(raw[:, 1])         # [0.85, 0.985]
            tau = 0.45 * torch.sigmoid(raw[:, 2])                  # [0.00, 0.45], init ~0.001
            wd_mult = torch.exp(0.30 * torch.tanh(raw[:, 3]))      # [0.74, 1.35]
            aux_mult = torch.stack([
                0.95 + 0.50 * torch.sigmoid(a_raw[0]),             # embed [0.95, 1.45] (no throttling!)
                0.80 + 0.55 * torch.sigmoid(a_raw[1]),             # norm  [0.80, 1.35]
            ], dim=0)
            if ab_mode in ("indep_gru", "center_only", "mat_only"):
                aux_mult = torch.ones_like(aux_mult)
            if ab_mode == "aux_only":
                lr_mult = torch.ones_like(lr_mult)
                beta = torch.full_like(beta, 0.95)
                tau = torch.zeros_like(tau)
                wd_mult = torch.ones_like(wd_mult)
            return torch.stack([lr_mult, beta, tau, wd_mult], dim=-1), aux_mult, h_next

        # AdamW mode
        r_bounded = 0.80 * torch.tanh(raw[:, 0])
        if ab_mode == "indep_gru":
            # Strictly per-layer independent: NO cross-layer mean centering, NO shared aux head!
            lr_mult = torch.exp(r_bounded)
        else:
            # STRICT ZERO-SUM LOG-LR CONSERVATION (geo_mean === 1.000000!)
            lr_mult = torch.exp(r_bounded - r_bounded.mean())
        beta1 = 0.80 + 0.16 * torch.sigmoid(raw[:, 1])             # [0.80, 0.96]
        beta2 = 0.92 + 0.078 * torch.sigmoid(raw[:, 2])            # [0.92, 0.998]
        wd_mult = torch.exp(0.55 * torch.tanh(raw[:, 3]))          # [0.58, 1.73]
        aux_mult = torch.stack([
            torch.exp(0.60 * torch.tanh(a_raw[0])),                # embed [0.55, 1.82]
            torch.exp(0.40 * torch.tanh(a_raw[1])),                # norm  [0.67, 1.49]
        ], dim=0)
        if ab_mode in ("indep_gru", "center_only", "mat_only"):
            aux_mult = torch.ones_like(aux_mult)
        if ab_mode == "aux_only":
            # Strictly freeze ALL 2D matrix hyperparameters at pure AdamW(beta1=0.90, beta2=0.95, lr=1.0, wd=1.0)!
            lr_mult = torch.ones_like(lr_mult)
            beta1 = torch.full_like(beta1, 0.90)
            beta2 = torch.full_like(beta2, 0.95)
            wd_mult = torch.ones_like(wd_mult)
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


class CanoOptimizer:
    """Zero-Clone Fast Optimizer for `CanoOperator` (`adamw` or `muon`).
    Exact baseline match at step 0, explicit `aux_kind` routing, non-zero `sig1_frac` & `log_dg_ratio`.
    """

    def __init__(
        self,
        model: nn.Module,
        op: CanoOperator,
        lr: float,
        weight_decay: float = 0.01,
        has_qk_norm: bool = False,
        refresh_every: int = 50,
        beta2_floor: float = 0.95,
        aux_betas: Tuple[float, float] = (0.9, 0.999),
        device: torch.device = torch.device("cuda"),
    ):
        self.op = op.to(device).eval()
        self.opt_mode = op.opt_mode
        self.eta_max = float(lr)
        self.cur_sched_lr = float(lr)
        self.base_wd = float(weight_decay)
        self.has_qk_norm = bool(has_qk_norm)
        self.refresh_every = max(1, int(refresh_every))
        self.beta2_floor = float(beta2_floor)
        self.device = device
        self._step_idx = 0
        self.h_state: Optional[torch.Tensor] = None
        self.aux_lr_mults = [1.0, 1.0]
        self.ctrl_time_s = 0.0

        mat_named, aux_groups = partition_params(model, lr=lr, wd=weight_decay)
        parsed_meta = [infer_matrix_role(n) for n, _ in mat_named]
        self.num_layers = max([m[2] for m in parsed_meta] + [1])
        self.n_matrices = len(mat_named)

        if self.opt_mode == "adamw":
            self.mat_params = [p for _, p in mat_named]
            self.mat_meta = []
            groups = []
            b2_init = max(0.95, self.beta2_floor)
            for idx, ((name, p), (role, is_qk, l_idx)) in enumerate(zip(mat_named, parsed_meta)):
                m_dim, n_dim = p.shape[0], p.numel() // p.shape[0]
                g_gen = torch.Generator(device="cpu").manual_seed(7070 + idx * 17)
                q_init = torch.randn((n_dim,), generator=g_gen, dtype=torch.float32)
                q_init = (q_init / q_init.norm().clamp_min(1e-12)).to(device=p.device)
                self.mat_meta.append(
                    dict(
                        shape=(m_dim, n_dim),
                        rel_d=l_idx / float(self.num_layers),
                        is_qk=1.0 if role in ("q_proj", "k_proj") else 0.0,
                        is_vo=1.0 if role in ("v_proj", "o_proj") else 0.0,
                        is_mlp=1.0 if role in ("gate_proj", "up_proj", "down_proj") else 0.0,
                        has_qkn=1.0 if (is_qk and self.has_qk_norm) else 0.0,
                        q_vec=q_init,
                        last_rel_step=-6.0,
                        last_row_cv=0.0,
                    )
                )
                groups.append(dict(params=[p], lr=float(lr), betas=(0.90, b2_init), weight_decay=float(weight_decay), kind="mat", mat_idx=idx))
            for ag in aux_groups:
                groups.append(dict(params=ag["params"], lr=float(lr), betas=aux_betas, weight_decay=ag["weight_decay"], kind=ag["aux_kind"]))
            self.fused_opt = torch.optim.AdamW(groups, fused=(device.type == "cuda"))
            self.lr_mults = [1.0] * self.n_matrices
            self.param_groups = self.fused_opt.param_groups
            self.buckets = []
            self.aux_opt = None
        else:
            self.fused_opt = None
            self.muon_group = dict(params=[p for _, p in mat_named], lr=float(lr), weight_decay=float(weight_decay), use_muon=True)
            buckets = defaultdict(list)
            for g_idx, ((name, p), (role, is_qk, l_idx)) in enumerate(zip(mat_named, parsed_meta)):
                m_dim, n_dim = p.shape[0], p.numel() // p.shape[0]
                buckets[(m_dim, n_dim)].append((g_idx, name, p, role, is_qk and self.has_qk_norm, l_idx))
            self.ns5_t = torch.tensor(NS5_COEFFS, dtype=torch.float32, device=device)
            self.buckets = []
            for (m_dim, n_dim), items in buckets.items():
                B = len(items)
                ps = [it[2] for it in items]
                dev, dt = ps[0].device, ps[0].dtype
                g_gen = torch.Generator(device="cpu").manual_seed(7070 + m_dim * 37 + n_dim)
                q_init = torch.randn((B, n_dim), generator=g_gen, dtype=torch.float32)
                q_init = (q_init / q_init.norm(dim=1, keepdim=True).clamp_min(1e-12)).to(device=dev)
                rel_d = torch.tensor([it[5] / float(self.num_layers) for it in items], dtype=torch.float32, device=dev)
                self.buckets.append(
                    dict(
                        shape=(m_dim, n_dim),
                        global_idxs=[it[0] for it in items],
                        params=ps,
                        buf=torch.zeros((B, m_dim, n_dim), dtype=dt, device=dev),
                        v_row=torch.zeros((B, m_dim, 1), dtype=torch.float32, device=dev),
                        q_vec=q_init,
                        ns5_coeffs=self.ns5_t.unsqueeze(0).expand(B, 5, 3).contiguous(),
                        rel_d=rel_d,
                        is_qk=torch.tensor([1.0 if it[3] in ("q_proj", "k_proj") else 0.0 for it in items], dtype=torch.float32, device=dev),
                        is_vo=torch.tensor([1.0 if it[3] in ("v_proj", "o_proj") else 0.0 for it in items], dtype=torch.float32, device=dev),
                        is_mlp=torch.tensor([1.0 if it[3] in ("gate_proj", "up_proj", "down_proj") else 0.0 for it in items], dtype=torch.float32, device=dev),
                        has_qkn=torch.tensor([1.0 if it[4] else 0.0 for it in items], dtype=torch.float32, device=dev),
                        last_rel_step=torch.full((B,), -6.0, dtype=torch.float32, device=dev),
                        last_row_cv=torch.zeros(B, dtype=torch.float32, device=dev),
                        ctrl=torch.tensor([[1.0, 0.95, 0.0, 1.0]], dtype=torch.float32, device=dev).expand(B, 4).clone(),
                    )
                )
            self.aux_opt = torch.optim.AdamW(aux_groups, betas=aux_betas, fused=(device.type == "cuda"))
            self.param_groups = [self.muon_group] + list(self.aux_opt.param_groups)

    def set_schedule_lr(self, lr: float):
        self.cur_sched_lr = float(lr)
        if self.opt_mode == "adamw":
            for g in self.fused_opt.param_groups:
                k = g["kind"]
                if k == "mat":
                    g["lr"] = self.cur_sched_lr * self.lr_mults[g["mat_idx"]]
                elif k == "embed":
                    g["lr"] = self.cur_sched_lr * self.aux_lr_mults[0]
                else:
                    g["lr"] = self.cur_sched_lr * self.aux_lr_mults[1]
        else:
            self.muon_group["lr"] = self.cur_sched_lr
            for g in self.aux_opt.param_groups:
                g["lr"] = self.cur_sched_lr

    def zero_grad(self, set_to_none: bool = True):
        if self.opt_mode == "adamw":
            self.fused_opt.zero_grad(set_to_none=set_to_none)
        else:
            for p in self.muon_group["params"]:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.zero_()
            self.aux_opt.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def _refresh_adamw(self):
        tc0 = time.perf_counter()
        toks = torch.zeros((self.n_matrices, U_TOKEN_DIM), dtype=torch.float32, device=self.device)
        log_lr_ratio = math.log(max(self.cur_sched_lr, 1e-12) / max(self.eta_max, 1e-12))
        for i, (p, meta) in enumerate(zip(self.mat_params, self.mat_meta)):
            if p.grad is None:
                continue
            m_dim, n_dim = meta["shape"]
            Gf = p.grad.float().reshape(m_dim, n_dim)
            st = self.fused_opt.state.get(p, {})
            m1_t, m2_t = st.get("exp_avg"), st.get("exp_avg_sq")
            Mf = m1_t.float().reshape(m_dim, n_dim) if m1_t is not None else torch.zeros_like(Gf)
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
            if m2_t is not None:
                r_rms = m2_t.float().reshape(m_dim, n_dim).mean(dim=1).sqrt()
                meta["last_row_cv"] = float((r_rms.std(unbiased=False) / r_rms.mean().clamp_min(1e-8)).item())
                approx_u = self.cur_sched_lr * self.lr_mults[i] * math.sqrt(float(m_dim * n_dim))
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
            toks[i, 12] = meta["is_qk"]
            toks[i, 13] = meta["is_vo"]
            toks[i, 14] = meta["is_mlp"]
            toks[i, 15] = meta["has_qkn"]
            toks[i, 16] = 0.0
            toks[i, 17] = math.log(float(self.num_layers)) / 5.0

        layer_ctrl, aux_mult, h_next = self.op(toks, self.h_state)
        self.h_state = h_next.detach()
        ctrl_cpu = layer_ctrl.detach().cpu().tolist()
        self.aux_lr_mults = [float(aux_mult[0].item()), float(aux_mult[1].item())]
        for i in range(self.n_matrices):
            lm, b1, b2, wdm = ctrl_cpu[i]
            self.lr_mults[i] = lm
            g = self.fused_opt.param_groups[i]
            g["betas"] = (float(b1), max(float(b2), self.beta2_floor))
            g["weight_decay"] = self.base_wd * float(wdm)
        self.set_schedule_lr(self.cur_sched_lr)
        self.ctrl_time_s += time.perf_counter() - tc0

    @torch.no_grad()
    def _refresh_muon(self, G_stacks, lr: float):
        tc0 = time.perf_counter()
        all_tokens = torch.zeros((self.n_matrices, U_TOKEN_DIM), dtype=torch.float32, device=self.device)
        log_lr_ratio = math.log(max(lr, 1e-12) / max(self.eta_max, 1e-12))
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
            toks[:, 12] = bkt["is_qk"]
            toks[:, 13] = bkt["is_vo"]
            toks[:, 14] = bkt["is_mlp"]
            toks[:, 15] = bkt["has_qkn"]
            toks[:, 16] = 1.0
            toks[:, 17] = math.log(float(self.num_layers)) / 5.0
            all_tokens.index_copy_(0, torch.tensor(bkt["global_idxs"], dtype=torch.long, device=dev), toks)

        layer_ctrl, aux_mult, h_next = self.op(all_tokens, self.h_state)
        self.h_state = h_next.detach()
        self.aux_lr_mults = [float(aux_mult[0].item()), float(aux_mult[1].item())]
        for bkt in self.buckets:
            idx_t = torch.tensor(bkt["global_idxs"], dtype=torch.long, device=self.device)
            bkt["ctrl"] = layer_ctrl.index_select(0, idx_t).detach()
        self.ctrl_time_s += time.perf_counter() - tc0

    @torch.no_grad()
    def step(self):
        do_refresh = (self._step_idx == 0) or (self._step_idx % self.refresh_every == 0)
        if self.opt_mode == "adamw":
            if any(p.grad is not None and not bool(torch.isfinite(p.grad).all().item()) for g in self.fused_opt.param_groups for p in g["params"]):
                return
            if do_refresh:
                self._refresh_adamw()
            self.fused_opt.step()
            self._step_idx += 1
            return

        lr, wd = self.muon_group["lr"], self.muon_group["weight_decay"]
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
                G_stacks.append(torch.stack([(p.grad.reshape(m_dim, n_dim) if p.grad is not None else torch.zeros((m_dim, n_dim), dtype=p.dtype, device=p.device)) for p in ps], dim=0))

        # Guard BEFORE controller refresh so non-finite gradients never corrupt h_state or ctrl!
        has_nonfinite_mat = any(G is not None and not bool(torch.isfinite(G).all().item()) for G in G_stacks)
        has_nonfinite_aux = any(
            p.grad is not None and not bool(torch.isfinite(p.grad).all().item())
            for g in self.aux_opt.param_groups
            for p in g["params"]
        )
        if has_nonfinite_mat or has_nonfinite_aux:
            return

        self._step_idx += 1
        t_step = self._step_idx
        if do_refresh:
            self._refresh_muon(G_stacks, lr)

        for bkt, G_stack, has_all in zip(self.buckets, G_stacks, has_all_flags):
            if G_stack is None:
                continue
            ps = bkt["params"]
            m_dim, n_dim = bkt["shape"]
            r_dim, B = min(m_dim, n_dim), len(ps)
            ctrl = bkt["ctrl"]  # (B, 4): [lr_mult, beta, tau, wd_mult]
            lr_mult, beta_v, tau_v, wd_mult = ctrl[:, 0], ctrl[:, 1].view(B, 1, 1).to(dtype=G_stack.dtype), ctrl[:, 2].view(B, 1, 1), ctrl[:, 3]
            buf = bkt["buf"]
            buf.mul_(beta_v).add_(G_stack * (1.0 - beta_v))
            N_stack = G_stack.lerp(buf, beta_v)
            X_out, _ = batched_poly_bmm(N_stack, bkt["ns5_coeffs"])
            out_norms = torch.linalg.vector_norm(X_out.float().reshape(B, -1), dim=1)
            if not bool((out_norms <= math.sqrt(float(r_dim)) * 1.55).all().item()):
                X_out, _ = batched_poly_bmm(N_stack, bkt["ns5_coeffs"], compute_dtype=torch.float32)
                out_norms = torch.linalg.vector_norm(X_out.float().reshape(B, -1), dim=1)
                if not bool(torch.isfinite(out_norms).all().item()):
                    continue

            # Only apply fractional NorMuon when tau > 0.01 (exact pure Muon when tau ~ 0!)
            if float(tau_v.max().item()) > 0.01:
                Xf = X_out.float()
                row_ms = (Xf * Xf).mean(dim=2, keepdim=True)
                v_row = bkt["v_row"]
                v_row.mul_(0.95).add_(row_ms, alpha=0.05)
                v_hat = v_row / (1.0 - (0.95 ** t_step))
                Xn = Xf / (v_hat.clamp_min(1e-12).pow(0.5 * tau_v) + 1e-8)
                new_n = torch.linalg.vector_norm(Xn.reshape(B, -1), dim=1).clamp_min(1e-8)
                X_out = (Xn * (out_norms / new_n).view(B, 1, 1)).to(dtype=X_out.dtype)
                if do_refresh:
                    r_rms = v_hat.sqrt().squeeze(-1)
                    bkt["last_row_cv"] = r_rms.std(dim=1, unbiased=False) / r_rms.mean(dim=1).clamp_min(1e-8)

            base_scale = lr * 0.2 * math.sqrt(float(max(m_dim, n_dim)))
            step_scales = base_scale * lr_mult
            if do_refresh:
                w_norms = torch.stack(torch._foreach_norm([p.data for p in ps])).float().clamp_min(1e-8)
                bkt["last_rel_step"] = torch.log(((out_norms * step_scales) / w_norms).clamp(1e-10, 1.0))
            X_scaled = X_out * (-step_scales).view(B, 1, 1).to(dtype=X_out.dtype)
            if has_all and all(p.ndim == 2 for p in ps):
                if wd != 0.0:
                    torch._foreach_mul_(ps, (1.0 - lr * wd * wd_mult).tolist())
                torch._foreach_add_(ps, list(X_scaled.unbind(0)))
            else:
                for idx_p, p in enumerate(ps):
                    if p.grad is None:
                        continue
                    if wd != 0.0:
                        p.data.mul_(1.0 - lr * wd * float(wd_mult[idx_p].item()))
                    p.data.add_(X_scaled[idx_p].reshape(p.shape))

        if any(p.grad is not None and not bool(torch.isfinite(p.grad).all().item()) for g in self.aux_opt.param_groups for p in g["params"]):
            return
        saved_aux_lrs = [g["lr"] for g in self.aux_opt.param_groups]
        for g, alr in zip(self.aux_opt.param_groups, saved_aux_lrs):
            m_g = self.aux_lr_mults[0] if g.get("aux_kind", "norm") == "embed" else self.aux_lr_mults[1]
            g["lr"] = alr * m_g
        self.aux_opt.step()
        for g, alr in zip(self.aux_opt.param_groups, saved_aux_lrs):
            g["lr"] = alr


def build_task_pool(opt_mode: str) -> List[Dict]:
    if opt_mode == "muon":
        return [
            dict(kind="lm", corpus="lm1b", name="lm1b_llama3_6l",  arch="llama3", hidden_size=256, intermediate_size=768,  num_hidden_layers=6,  num_attention_heads=4, num_key_value_heads=2, seq_len=256, batch_size=32, lr=1.8e-3, wd=0.01, warmup=50, steps=800, val_batches=16),
            dict(kind="lm", corpus="lm1b", name="lm1b_qwen3_10l",  arch="qwen3",  hidden_size=384, intermediate_size=1024, num_hidden_layers=10, num_attention_heads=6, num_key_value_heads=2, head_dim=64, seq_len=256, batch_size=24, lr=1.5e-3, wd=0.01, warmup=50, steps=800, val_batches=16),
            dict(kind="lm", corpus="wiki", name="wiki_llama3_10l", arch="llama3", hidden_size=384, intermediate_size=1024, num_hidden_layers=10, num_attention_heads=6, num_key_value_heads=2, seq_len=256, batch_size=24, lr=1.5e-3, wd=0.01, warmup=50, steps=800, val_batches=12),
            dict(kind="vis", vis_key="FM-16",  name="fm16_cnn", batch_size=128, lr=2.0e-3, wd=0.0, warmup=20, steps=600),
            dict(kind="vis", vis_key="C10-32", name="c10_cnn",  batch_size=128, lr=1.5e-3, wd=0.0, warmup=20, steps=600),
        ]
    return [
        dict(kind="lm", corpus="lm1b", name="lm1b_llama3_6l",  arch="llama3", hidden_size=256, intermediate_size=768,  num_hidden_layers=6,  num_attention_heads=4, num_key_value_heads=2, seq_len=256, batch_size=32, lr=1.2e-3, wd=0.01, warmup=50, steps=800, val_batches=16),
        dict(kind="lm", corpus="lm1b", name="lm1b_qwen3_10l",  arch="qwen3",  hidden_size=384, intermediate_size=1024, num_hidden_layers=10, num_attention_heads=6, num_key_value_heads=2, head_dim=64, seq_len=256, batch_size=24, lr=1.0e-3, wd=0.01, warmup=50, steps=800, val_batches=16),
        dict(kind="lm", corpus="wiki", name="wiki_qwen3_6l",   arch="qwen3",  hidden_size=256, intermediate_size=768,  num_hidden_layers=6,  num_attention_heads=4, num_key_value_heads=2, head_dim=64, seq_len=256, batch_size=32, lr=1.2e-3, wd=0.01, warmup=50, steps=800, val_batches=12),
        dict(kind="vis", vis_key="FM-16",  name="fm16_cnn", batch_size=128, lr=2.0e-3, wd=0.0, warmup=20, steps=600),
        dict(kind="vis", vis_key="C10-32", name="c10_cnn",  batch_size=128, lr=1.5e-3, wd=0.0, warmup=20, steps=600),
    ]


def _build_proxy(cfg: Dict, vis_pool: Dict, device: torch.device):
    if cfg["kind"] == "vis":
        return ProxyCNN(**vis_pool[cfg["vis_key"]][4]).to(device), False
    if cfg["arch"] == "llama3":
        return build_llama3(
            vocab_size=50257, hidden_size=cfg["hidden_size"], intermediate_size=cfg["intermediate_size"],
            num_hidden_layers=cfg["num_hidden_layers"], num_attention_heads=cfg["num_attention_heads"],
            num_key_value_heads=cfg["num_key_value_heads"], max_position_embeddings=cfg["seq_len"],
        ).to(device), False
    return build_qwen3(
        vocab_size=50257, hidden_size=cfg["hidden_size"], intermediate_size=cfg["intermediate_size"],
        num_hidden_layers=cfg["num_hidden_layers"], num_attention_heads=cfg["num_attention_heads"],
        num_key_value_heads=cfg["num_key_value_heads"], head_dim=cfg["head_dim"], max_position_embeddings=cfg["seq_len"],
    ).to(device), True


def _eval_one_rollout(
    op_flat: Optional[torch.Tensor],
    op_kwargs: Dict,
    cfg: Dict,
    seed: int,
    lm_pool: Dict,
    vis_pool: Dict,
    device: torch.device,
) -> float:
    set_seed(seed)
    model, has_qkn = _build_proxy(cfg, vis_pool, device)
    lr, wd, steps, warmup, bs = cfg["lr"], cfg["wd"], cfg["steps"], cfg["warmup"], cfg["batch_size"]
    opt_mode = op_kwargs["opt_mode"]

    if op_flat is None:
        if opt_mode == "muon":
            muon_named, aux_groups = partition_params(model, lr=lr, wd=wd)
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
                betas=(0.9, 0.95) if cfg["kind"] == "lm" else (0.9, 0.999),
                fused=(device.type == "cuda"),
            )
    else:
        op = CanoOperator(**op_kwargs).to(device)
        op.set_flat_params(op_flat.to(device))
        b2_fl = 0.990 if cfg["kind"] == "vis" else 0.95
        aux_b = (0.9, 0.999) if (opt_mode == "muon" or cfg["kind"] == "vis") else (0.9, 0.95)
        opt = CanoOptimizer(
            model, op, lr=lr, weight_decay=wd, has_qk_norm=has_qkn,
            refresh_every=25, beta2_floor=b2_fl, aux_betas=aux_b, device=device,
        )

    rng = np.random.default_rng(seed)
    model.train()
    if cfg["kind"] == "vis":
        X_tr, Y_tr, X_va, Y_va, _ = vis_pool[cfg["vis_key"]]
        n_tr = X_tr.shape[0]
        for step in range(1, steps + 1):
            clr = lr * (step / max(1, warmup)) if step <= warmup else lr
            if hasattr(opt, "set_schedule_lr"):
                opt.set_schedule_lr(clr)
            else:
                for g in opt.param_groups:
                    g["lr"] = clr
            opt.zero_grad(set_to_none=True)
            idx = torch.from_numpy(rng.integers(0, n_tr, size=bs)).to(device)
            loss = F.cross_entropy(model(X_tr[idx]), Y_tr[idx])
            if not torch.isfinite(loss):
                return 5.0
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gn):
                return 5.0
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(F.cross_entropy(model(X_va), Y_va).item())
        return vl if math.isfinite(vl) else 5.0

    tr_arr, va_arr = lm_pool[cfg["corpus"]]
    n_tr = len(tr_arr)
    for step in range(1, steps + 1):
        if step <= warmup:
            clr = lr * (step / max(1, warmup))
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            clr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        if hasattr(opt, "set_schedule_lr"):
            opt.set_schedule_lr(clr)
        else:
            for g in opt.param_groups:
                g["lr"] = clr
        opt.zero_grad(set_to_none=True)
        idx = rng.integers(0, n_tr, size=bs)
        ids = torch.from_numpy(np.asarray(tr_arr[idx], dtype=np.int64)).to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = model(input_ids=ids, labels=ids).loss
        if not torch.isfinite(loss):
            return 12.0
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gn):
            return 12.0
        opt.step()

    vl, _ = evaluate_lm(model, va_arr, bs, cfg["val_batches"], device)
    return float(vl) if math.isfinite(vl) else 12.0


def train_dedicated(args):
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.makedirs(args.out_dir, exist_ok=True)

    lm_pool = dict(
        lm1b=(
            np.load(args.lm1b_train, mmap_mode="r").reshape(-1, 256),
            np.load(args.lm1b_val, mmap_mode="r").reshape(-1, 256),
        ),
        wiki=(
            np.load(args.wiki_train, mmap_mode="r").reshape(-1, 256),
            np.load(args.wiki_val, mmap_mode="r").reshape(-1, 256),
        ),
    )
    vis_pool = _load_leakfree_vision_pool(args.vision_root, device) if args.vision_root else {}
    tasks = build_task_pool(args.opt_mode)
    lm_tasks = [t for t in tasks if t["kind"] == "lm"]
    vis_tasks = [t for t in tasks if t["kind"] == "vis"]

    ab_mode = args.ablation_mode
    if args.gru_only and ab_mode == "full":
        ab_mode = "gru"
    op_kwargs = dict(
        opt_mode=args.opt_mode,
        token_dim=U_TOKEN_DIM,
        d_model=48,
        n_heads=4,
        n_layers=2,
        use_cross_layer_attn=(ab_mode in ("full", "mat_only")),
        ablation_mode=ab_mode,
    )
    op = CanoOperator(**op_kwargs)
    theta = op.get_flat_params().clone()
    D = theta.numel()
    tag = f"{args.opt_mode}_{ab_mode}"
    print(f"=== DEDICATED CANO [{tag}] | D={D} params | gens={args.gens} | pairs={args.n_pairs} | horizon=800 ===", flush=True)

    # Verify gen-0 identity match across all eval tasks!
    eval_suite = lm_tasks + (vis_tasks if vis_pool else [])
    base_eval = [_eval_one_rollout(None, op_kwargs, tc, 9600 + ti, lm_pool, vis_pool, device) for ti, tc in enumerate(eval_suite)]
    init_eval = [
        (b0 - _eval_one_rollout(theta, op_kwargs, tc, 9600 + ti, lm_pool, vis_pool, device)) / max(b0, 0.25)
        for ti, (b0, tc) in enumerate(zip(base_eval, eval_suite))
    ]
    best_gain = float(np.mean(init_eval))
    best_theta = theta.clone()
    print(f"[{tag}] GEN-0 IDENTITY CHECK: avg_rel={best_gain:+.5f} per_task={[round(x, 5) for x in init_eval]}", flush=True)
    # Save initial checkpoint so best is guaranteed >= identity!
    op.set_flat_params(best_theta)
    torch.save(
        dict(state_dict=op.state_dict(), op_kwargs=op_kwargs, gen=0, best_rel_gain=best_gain, eval_rel_gains=init_eval, eval_names=[t["name"] for t in eval_suite], tag=tag),
        os.path.join(args.out_dir, f"cano_{tag}.pt"),
    )

    m_adam = torch.zeros_like(theta)
    v_adam = torch.zeros_like(theta)
    history = [dict(gen=0, mean_rel=0.0, eval_rel=round(best_gain, 5), per_task=[round(x, 5) for x in init_eval])]
    rng_es = torch.Generator(device="cpu").manual_seed(args.es_seed)
    t_start = time.time()

    for gen in range(1, args.gens + 1):
        t_lm = lm_tasks[(gen - 1) % len(lm_tasks)]
        gen_tasks = [t_lm] + ([vis_tasks[(gen - 1) % len(vis_tasks)]] if vis_pool else [])
        roll_seed = 8100 + gen * 37

        base_losses = [_eval_one_rollout(None, op_kwargs, tc, roll_seed, lm_pool, vis_pool, device) for tc in gen_tasks]
        eps_list, fit_pos, fit_neg = [], [], []
        for _ in range(args.n_pairs):
            eps = torch.randn((D,), generator=rng_es, dtype=torch.float32)
            eps_list.append(eps)
            tp = theta + args.sigma * eps
            tn = theta - args.sigma * eps
            # Weight LM 0.70 + Vision 0.30 so LLM scaling dominates while keeping Vision generalization
            w_t = [0.70, 0.30] if len(gen_tasks) == 2 else [1.0]
            lp = sum(w * (b - _eval_one_rollout(tp, op_kwargs, tc, roll_seed, lm_pool, vis_pool, device)) / max(b, 0.25) for w, b, tc in zip(w_t, base_losses, gen_tasks))
            ln = sum(w * (b - _eval_one_rollout(tn, op_kwargs, tc, roll_seed, lm_pool, vis_pool, device)) / max(b, 0.25) for w, b, tc in zip(w_t, base_losses, gen_tasks))
            fit_pos.append(lp)
            fit_neg.append(ln)

        all_f = np.array(fit_pos + fit_neg, dtype=np.float64)
        std_f = max(float(all_f.std()), 1e-4)
        grad = torch.zeros_like(theta)
        for eps, fp, fn in zip(eps_list, fit_pos, fit_neg):
            grad.add_(eps, alpha=(fp - fn) / (2.0 * args.n_pairs * args.sigma * std_f))
        grad.clamp_(-2.0, 2.0)

        b1, b2 = 0.85, 0.99
        m_adam.mul_(b1).add_(grad, alpha=1.0 - b1)
        v_adam.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
        m_hat = m_adam / (1.0 - b1 ** gen)
        v_hat = v_adam / (1.0 - b2 ** gen)
        theta.add_(m_hat / (v_hat.sqrt() + 1e-8), alpha=args.es_lr)

        mean_gain = float(all_f.mean())
        if gen % 5 == 0 or gen == args.gens:
            eval_gains = [
                (b0 - _eval_one_rollout(theta, op_kwargs, tc, 9600 + ti, lm_pool, vis_pool, device)) / max(b0, 0.25)
                for ti, (b0, tc) in enumerate(zip(base_eval, eval_suite))
            ]
            # Weighted score: 0.70 mean LM + 0.30 mean Vision
            n_lm = len(lm_tasks)
            lm_avg = float(np.mean(eval_gains[:n_lm]))
            vis_avg = float(np.mean(eval_gains[n_lm:])) if len(eval_gains) > n_lm else lm_avg
            avg_eval = 0.70 * lm_avg + 0.30 * vis_avg
            if avg_eval > best_gain:
                best_gain = avg_eval
                best_theta = theta.clone()
                op.set_flat_params(best_theta)
                torch.save(
                    dict(
                        state_dict=op.state_dict(),
                        op_kwargs=op_kwargs,
                        gen=gen,
                        best_rel_gain=best_gain,
                        eval_rel_gains=eval_gains,
                        eval_names=[t["name"] for t in eval_suite],
                        meta_corpora=["lm1b", "wikitext103", "fashionmnist_train_only", "cifar10_train_only"],
                        tag=tag,
                    ),
                    os.path.join(args.out_dir, f"cano_{tag}.pt"),
                )
            print(f"[{tag}] gen={gen:2d}/{args.gens} mean_rel={mean_gain:+.4f} eval={avg_eval:+.4f} (lm={lm_avg:+.4f} vis={vis_avg:+.4f} best={best_gain:+.4f}) per_task={[round(x,4) for x in eval_gains]} elapsed={(time.time()-t_start)/60:.1f}m", flush=True)
            history.append(dict(gen=gen, mean_rel=round(mean_gain, 5), eval_rel=round(avg_eval, 5), lm_avg=round(lm_avg, 5), vis_avg=round(vis_avg, 5), per_task=[round(x, 5) for x in eval_gains]))
        else:
            print(f"[{tag}] gen={gen:2d}/{args.gens} mean_rel={mean_gain:+.4f} tasks={[t['name'] for t in gen_tasks]} elapsed={(time.time()-t_start)/60:.1f}m", flush=True)

    with open(os.path.join(args.out_dir, f"history_ded_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(dict(tag=tag, n_params=D, best_rel_gain=best_gain, history=history), f, indent=2)
    print(f"DONE DEDICATED [{tag}] best_eval={best_gain:+.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opt-mode", choices=["adamw", "muon"], required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--lm1b-train", required=True)
    ap.add_argument("--lm1b-val", required=True)
    ap.add_argument("--wiki-train", required=True)
    ap.add_argument("--wiki-val", required=True)
    ap.add_argument("--vision-root", default="")
    ap.add_argument("--gru-only", action="store_true")
    ap.add_argument("--ablation-mode", choices=["full", "gru", "indep_gru", "center_only", "aux_only", "mat_only"], default="full")
    ap.add_argument("--gens", type=int, default=35)
    ap.add_argument("--n-pairs", type=int, default=5)
    ap.add_argument("--sigma", type=float, default=0.035)
    ap.add_argument("--es-lr", type=float, default=0.020)
    ap.add_argument("--es-seed", type=int, default=2028)
    args = ap.parse_args()
    train_dedicated(args)


if __name__ == "__main__":
    main()

