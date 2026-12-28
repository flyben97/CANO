"""Spectral and parameter-partitioning primitives for CANO."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

# Standard 5-step Newton-Schulz quintic odd polynomial coefficients for Muon orthogonalization.
NS5_COEFFS: List[Tuple[float, float, float]] = [(3.4445, -4.7750, 2.0315)] * 5


@torch.no_grad()
def batched_poly_bmm(
    X_stack: torch.Tensor,
    coeffs_bkc: torch.Tensor,
    compute_dtype: Optional[torch.dtype] = None,
    eps: float = 1e-7,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply K-step per-matrix quintic odd polynomial to a batch (B, m, n) via `torch.bmm`."""
    B, m, n = X_stack.shape
    orig_dtype = X_stack.dtype
    if compute_dtype is None:
        if X_stack.is_cuda and torch.cuda.is_bf16_supported():
            compute_dtype = torch.bfloat16
        else:
            compute_dtype = orig_dtype

    norm_dtype = torch.float64 if compute_dtype == torch.float64 else torch.float32
    X_norm = X_stack.to(dtype=norm_dtype)
    norms = torch.linalg.vector_norm(X_norm.reshape(B, -1), dim=1)
    safe_norms = norms.clamp_min(eps)
    nonzero_mask = (norms > eps).to(dtype=norm_dtype).view(B, 1, 1)

    X = (X_norm / safe_norms.view(B, 1, 1)) * nonzero_mask
    transposed = m > n
    if transposed:
        X = X.transpose(1, 2).contiguous()
    X = X.to(dtype=compute_dtype)

    K = coeffs_bkc.shape[1]
    c_dev = coeffs_bkc.to(device=X.device, dtype=compute_dtype)
    for k in range(K):
        ak = c_dev[:, k, 0].view(B, 1, 1)
        bk = c_dev[:, k, 1].view(B, 1, 1)
        ck = c_dev[:, k, 2].view(B, 1, 1)
        G = torch.bmm(X, X.transpose(1, 2))
        G2 = torch.bmm(G, G)
        P = bk * G + ck * G2
        X = ak * X + torch.bmm(P, X)

    if transposed:
        X = X.transpose(1, 2).contiguous()
    return X.to(dtype=orig_dtype), norms


def infer_matrix_role(name: str) -> Tuple[str, bool, int]:
    """Infer architectural role label, QK-norm eligibility, and layer index from parameter name."""
    nl = name.lower()
    layer_idx = 0
    for tok in nl.split("."):
        if tok.isdigit():
            layer_idx = int(tok) + 1
            break
    if "q_proj" in nl:
        return "q_proj", True, layer_idx
    if "k_proj" in nl:
        return "k_proj", True, layer_idx
    if "v_proj" in nl:
        return "v_proj", False, layer_idx
    if "o_proj" in nl:
        return "o_proj", False, layer_idx
    if "gate_proj" in nl:
        return "gate_proj", False, layer_idx
    if "up_proj" in nl:
        return "up_proj", False, layer_idx
    if "down_proj" in nl:
        return "down_proj", False, layer_idx
    return "other_2d", False, layer_idx


def partition_params(
    model: nn.Module, lr: float, wd: float
) -> Tuple[List[Tuple[str, nn.Parameter]], List[Dict]]:
    """Partition model parameters into eligible weight matrices and auxiliary groups (deduplicated)."""
    seen_ids = set()
    muon_named: List[Tuple[str, nn.Parameter]] = []
    aux_decay: List[nn.Parameter] = []
    aux_nodecay: List[nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        nl = name.lower()
        is_emb_or_head = any(
            k in nl for k in ("embed", "lm_head", "wte", "wpe", "head.weight", "fc_out", "readout")
        )
        is_true_matrix = (
            p.ndim >= 2
            and (not p.is_complex())
            and min(p.shape[0], p.numel() // max(1, p.shape[0])) >= 2
        )
        if is_true_matrix and (not is_emb_or_head):
            muon_named.append((name, p))
        elif p.ndim >= 2:
            aux_decay.append(p)
        else:
            aux_nodecay.append(p)

    aux_groups: List[Dict] = []
    if aux_decay:
        aux_groups.append(dict(params=aux_decay, lr=lr, weight_decay=wd, use_muon=False, aux_kind="embed"))
    if aux_nodecay:
        aux_groups.append(dict(params=aux_nodecay, lr=lr, weight_decay=0.0, use_muon=False, aux_kind="norm"))
    return muon_named, aux_groups
