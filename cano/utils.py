"""Shared utilities, baseline Muon, tail EMA, and proxy helpers for CANO."""
from __future__ import annotations

import math
import random
import time
from collections import defaultdict
from itertools import chain
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn

from .spectral import NS5_COEFFS, batched_poly_bmm

U_TOKEN_DIM: int = 18

PROXY_VISION_SPECS: Dict[str, Dict] = {
    "FM-16": {
        "dataset": "FashionMNIST",
        "norm": ((0.1307,), (0.3081,)),
        "net_args": {"hid": (16, 32, 32), "in_channels": 1, "im_size": 28, "num_classes": 10},
    },
    "C10-32": {
        "dataset": "CIFAR10",
        "norm": ((0.49139968, 0.48215827, 0.44653124), (0.24703233, 0.24348505, 0.26158768)),
        "net_args": {"hid": (32, 64, 64), "in_channels": 3, "im_size": 32, "num_classes": 10},
    },
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _inv_sig(y: float, lo: float, hi: float) -> float:
    p = min(max((y - lo) / (hi - lo), 1e-4), 1.0 - 1e-4)
    return math.log(p / (1.0 - p))


class ProxyCNN(nn.Module):
    """Compact 3-layer convolutional proxy classifier matching FM-16 / C10-32 proxy tasks."""

    def __init__(
        self,
        hid=(16, 32, 32),
        activ=nn.ReLU,
        conv: bool = True,
        im_size: int = 28,
        in_channels: int = 1,
        pool: bool = False,
        gap: bool = True,
        stride: int = 1,
        num_classes: int = 10,
        kernel_size: int = 3,
        bias: bool = True,
    ):
        super().__init__()
        self.hid = (hid,) if not isinstance(hid, (tuple, list)) else hid
        if conv:
            layer, first_dim, last_dim = (
                nn.Conv2d,
                in_channels,
                self.hid[-1] * int(np.ceil(im_size / (2 ** len(self.hid)))) ** 2,
            )
            layer_args = {"kernel_size": kernel_size, "bias": bias}
        else:
            layer, first_dim, last_dim = nn.Linear, in_channels * im_size**2, self.hid[-1]
            layer_args = {"bias": bias}

        if pool:
            last_dim = self.hid[-1] * 9
            pool_hid = 64
        else:
            if gap:
                last_dim = self.hid[-1]
            pool_hid = last_dim

        def layer_fn(i, h):
            if conv:
                return layer(
                    first_dim if i == 0 else self.hid[i - 1],
                    h,
                    stride=1 if pool else (2 if i == 0 else stride),
                    padding=(0 if i == 0 else "same") if stride == 1 else 1,
                    **layer_args,
                )
            return layer(first_dim if i == 0 else self.hid[i - 1], h, **layer_args)

        layers = [
            ([layer_fn(i, h), activ()] + ([nn.MaxPool2d(2, stride=1 if i == 0 else 2)] if pool else []))
            for i, h in enumerate(self.hid)
        ] + [
            (([nn.AdaptiveAvgPool2d(1), nn.Flatten()] if gap else [nn.Flatten()]) if conv else [])
            + ([nn.Linear(last_dim, pool_hid), activ()] if pool else [])
        ]
        self.fc = nn.Sequential(*chain.from_iterable(layers), nn.Linear(pool_hid, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if isinstance(self.fc[0], nn.Linear):
            x = x.view(len(x), -1)
        return self.fc(x)


def _load_leakfree_vision_pool(
    vision_root: str, device: torch.device
) -> Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict]]:
    """Load FashionMNIST & CIFAR-10 strictly from `train=True` (11/12 train vs 1/12 internal val)."""
    from torchvision import datasets, transforms

    pool = {}
    for key in ("FM-16", "C10-32"):
        spec = PROXY_VISION_SPECS[key]
        tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(*spec["norm"])])
        cls = getattr(datasets, spec["dataset"])
        ds_tr = cls(vision_root, train=True, download=False, transform=tf)
        n_all = len(ds_tr)
        n_tr = n_all - n_all // 12
        xs, ys = [], []
        for xb, yb in torch.utils.data.DataLoader(ds_tr, batch_size=2048, shuffle=False, num_workers=0):
            xs.append(xb)
            ys.append(yb)
        X = torch.cat(xs, dim=0)
        Y = torch.cat(ys, dim=0)
        pool[key] = (
            X[:n_tr].to(device),
            Y[:n_tr].to(device),
            X[n_tr:].to(device),
            Y[n_tr:].to(device),
            spec["net_args"],
        )
    return pool


@torch.no_grad()
def evaluate_lm(model: nn.Module, va_arr, batch_size: int, val_batches: int, device: torch.device):
    model.eval()
    total = 0.0
    n_b = min(val_batches, len(va_arr) // batch_size)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        for b in range(n_b):
            ids = torch.from_numpy(
                np.asarray(va_arr[b * batch_size : (b + 1) * batch_size], dtype=np.int64)
            ).to(device)
            total += float(model(input_ids=ids, labels=ids).loss.item())
    vloss = total / max(1, n_b)
    model.train()
    return vloss, math.exp(min(vloss, 20.0))


class FastBatchedMuon:
    """Batched 5-step Newton-Schulz Muon baseline optimizer with auxiliary AdamW."""

    def __init__(
        self,
        muon_named: List[Tuple[str, nn.Parameter]],
        aux_groups: List[Dict],
        lr: float,
        weight_decay: float = 0.01,
        momentum: float = 0.95,
        use_normuon: bool = False,
        normuon_beta2: float = 0.95,
        device: torch.device = torch.device("cuda"),
    ):
        self.use_normuon = bool(use_normuon)
        self.normuon_beta2 = float(normuon_beta2)
        self.device = device
        self._step_idx = 0

        muon_params = [p for _, p in muon_named]
        self.muon_group = dict(
            params=muon_params,
            lr=float(lr),
            weight_decay=float(weight_decay),
            use_muon=True,
            momentum=float(momentum),
            nesterov=True,
        )

        buckets: Dict[Tuple[int, int], List[Tuple[str, nn.Parameter]]] = defaultdict(list)
        for name, p in muon_named:
            m_dim, n_dim = p.shape[0], p.numel() // p.shape[0]
            buckets[(m_dim, n_dim)].append((name, p))

        self.ns5_t = torch.tensor(NS5_COEFFS, dtype=torch.float32, device=device)
        self.buckets: List[Dict] = []
        for (m_dim, n_dim), items in buckets.items():
            B = len(items)
            ps = [it[1] for it in items]
            dev, dt = ps[0].device, ps[0].dtype
            bkt = dict(
                shape=(m_dim, n_dim),
                params=ps,
                names=[it[0] for it in items],
                buf=torch.zeros((B, m_dim, n_dim), dtype=dt, device=dev),
                ns5_coeffs=self.ns5_t.unsqueeze(0).expand(B, 5, 3).contiguous(),
                fallbacks=0,
            )
            if self.use_normuon:
                bkt["v_row"] = torch.zeros((B, m_dim, 1), dtype=torch.float32, device=dev)
            self.buckets.append(bkt)

        self.aux_opt = torch.optim.AdamW(aux_groups, fused=(device.type == "cuda"))
        self.param_groups = [self.muon_group] + list(self.aux_opt.param_groups)
        self.skipped_nonfinite = 0

    def zero_grad(self, set_to_none: bool = True):
        for p in self.muon_group["params"]:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()
        self.aux_opt.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        all_grads = [p.grad for p in self.muon_group["params"] if p.grad is not None]
        for g in self.aux_opt.param_groups:
            for p in g["params"]:
                if p.grad is not None:
                    all_grads.append(p.grad)
        if all_grads:
            g_norms = torch.stack(torch._foreach_norm(all_grads))
            if not bool(torch.isfinite(g_norms).all().item()):
                self.skipped_nonfinite += 1
                return loss

        lr = self.muon_group["lr"]
        wd = self.muon_group["weight_decay"]
        beta = self.muon_group["momentum"]
        self._step_idx += 1
        t_step = self._step_idx

        for bkt in self.buckets:
            ps = bkt["params"]
            has_all = all(p.grad is not None for p in ps)
            if (not has_all) and all(p.grad is None for p in ps):
                continue
            m_dim, n_dim = bkt["shape"]
            r_dim = min(m_dim, n_dim)
            B = len(ps)
            if has_all:
                G_stack = torch.stack([p.grad.reshape(m_dim, n_dim) for p in ps], dim=0)
            else:
                G_stack = torch.stack(
                    [
                        (
                            p.grad.reshape(m_dim, n_dim)
                            if p.grad is not None
                            else torch.zeros((m_dim, n_dim), dtype=p.dtype, device=p.device)
                        )
                        for p in ps
                    ],
                    dim=0,
                )

            buf = bkt["buf"]
            buf.lerp_(G_stack, 1.0 - beta)
            N_stack = G_stack.lerp(buf, beta)

            X_out, _ = batched_poly_bmm(N_stack, bkt["ns5_coeffs"])
            out_norms = torch.linalg.vector_norm(X_out.float().reshape(B, -1), dim=1)
            max_env = math.sqrt(float(r_dim)) * 1.55
            if not bool((out_norms <= max_env).all().item()):
                bkt["fallbacks"] += 1
                X_out, _ = batched_poly_bmm(N_stack, bkt["ns5_coeffs"], compute_dtype=torch.float32)
                out_norms = torch.linalg.vector_norm(X_out.float().reshape(B, -1), dim=1)
                if not bool(torch.isfinite(out_norms).all().item()):
                    self.skipped_nonfinite += 1
                    continue

            if self.use_normuon:
                Xf = X_out.float()
                b2 = self.normuon_beta2
                row_ms = (Xf * Xf).mean(dim=2, keepdim=True)
                v_row = bkt["v_row"]
                v_row.mul_(b2).add_(row_ms, alpha=1.0 - b2)
                v_hat = v_row / (1.0 - (b2**t_step))
                Xn = Xf / (v_hat.sqrt() + 1e-8)
                new_n = torch.linalg.vector_norm(Xn.reshape(B, -1), dim=1).clamp_min(1e-8)
                X_out = (Xn * (out_norms / new_n).view(B, 1, 1)).to(dtype=X_out.dtype)

            scale = 0.2 * math.sqrt(float(max(m_dim, n_dim)))
            step_scale = lr * scale
            if has_all and all(p.ndim == 2 for p in ps):
                if wd != 0.0:
                    torch._foreach_mul_(ps, 1.0 - lr * wd)
                torch._foreach_add_(ps, list(X_out.unbind(0)), alpha=-step_scale)
            else:
                for idx_p, p in enumerate(ps):
                    if p.grad is None:
                        continue
                    if wd != 0.0:
                        p.data.mul_(1.0 - lr * wd)
                    p.data.add_(X_out[idx_p].reshape(p.shape), alpha=-step_scale)

        self.aux_opt.step()
        return loss


class TailWeightEMA:
    """Zero-overhead GPU weight EMA active in the final portion of training."""

    def __init__(self, model: nn.Module, start_step: int, update_every: int = 5, decay: float = 0.985):
        seen = set()
        self.params: List[nn.Parameter] = []
        for p in model.parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                self.params.append(p)
        self.start_step = int(start_step)
        self.update_every = int(update_every)
        self.decay = float(decay)
        self.ema: Optional[List[torch.Tensor]] = None
        self.backup: Optional[List[torch.Tensor]] = None

    @torch.no_grad()
    def update(self, step: int):
        if step < self.start_step:
            return
        if self.ema is None:
            self.ema = [p.data.detach().clone() for p in self.params]
            return
        if step % self.update_every == 0:
            torch._foreach_lerp_(self.ema, [p.data for p in self.params], 1.0 - self.decay)

    @torch.no_grad()
    def swap_in(self) -> bool:
        if self.ema is None:
            return False
        self.backup = [p.data.detach().clone() for p in self.params]
        for p, e in zip(self.params, self.ema):
            p.data.copy_(e)
        return True

    @torch.no_grad()
    def swap_out(self):
        if self.backup is None:
            return
        for p, b in zip(self.params, self.backup):
            p.data.copy_(b)
        self.backup = None
