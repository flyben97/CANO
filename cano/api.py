"""High-level loading and drop-in optimizer factory for pretrained CANO checkpoints."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import torch
from torch import nn

from .conv import CanoConvOperator, CanoConvOptimizer
from .dedicated import CanoOperator, CanoOptimizer

CHECKPOINT_DIR: Path = Path(__file__).resolve().parent.parent / "checkpoints"

CHECKPOINT_REGISTRY: Dict[str, str] = {
    "adamw": "cano_adamw_full.pt",
    "muon": "cano_muon_full.pt",
    "gru": "cano_adamw_gru.pt",
    "adamw_mat_only": "cano_adamw_mat_only.pt",
    "aux_only": "cano_adamw_aux_only.pt",
    "center_only": "cano_adamw_center_only.pt",
    "indep_gru": "cano_adamw_indep_gru.pt",
    "muon_gru": "cano_muon_gru.pt",
    "muon_mat_only": "cano_muon_mat_only.pt",
    "muon_aux_only": "cano_muon_aux_only.pt",
    "conv_adamw": "cano_conv_adamw.pt",
    "conv_muon": "cano_conv_muon.pt",
}


def list_checkpoints() -> Dict[str, Path]:
    """Return mapping of canonical CANO checkpoint aliases to local `.pt` paths."""
    return {k: CHECKPOINT_DIR / v for k, v in CHECKPOINT_REGISTRY.items()}


def resolve_checkpoint(checkpoint: Union[str, Path]) -> Path:
    """Resolve either a registry alias (e.g. `'adamw'`, `'muon'`, `'gru'`) or a file path."""
    if isinstance(checkpoint, str) and checkpoint in CHECKPOINT_REGISTRY:
        p = CHECKPOINT_DIR / CHECKPOINT_REGISTRY[checkpoint]
        if not p.is_file():
            raise FileNotFoundError(f"Bundled CANO checkpoint not found: {p}")
        return p
    p = Path(checkpoint)
    if not p.is_file():
        raise FileNotFoundError(f"CANO checkpoint not found: {p}")
    return p


def load_operator(
    checkpoint: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
) -> Union[CanoOperator, CanoConvOperator]:
    """Load and freeze any pretrained CANO checkpoint (dedicated, ablation, or conv)."""
    path = resolve_checkpoint(checkpoint)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    op_kwargs = dict(ck["op_kwargs"])
    state_dict = ck["state_dict"]

    is_conv = ("conv" in path.name.lower()) or (
        "ablation_mode" not in op_kwargs
        and "aux_head.bias" in state_dict
        and state_dict["aux_head.bias"].numel() == 3
    )
    op: Union[CanoOperator, CanoConvOperator]
    if is_conv:
        op = CanoConvOperator(**op_kwargs)
    else:
        op = CanoOperator(**op_kwargs)

    op.load_state_dict(state_dict, strict=True)
    op = op.to(torch.device(device)).eval()
    for p in op.parameters():
        p.requires_grad_(False)
    return op


def make_optimizer(
    model: nn.Module,
    checkpoint: Union[str, Path] = "adamw",
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    refresh_every: int = 50,
    has_qk_norm: bool = False,
    beta2_floor: float = 0.95,
    aux_betas: Optional[Tuple[float, float]] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> Union[CanoOptimizer, CanoConvOptimizer]:
    """Construct a ready-to-train CANO optimizer for `model` from a checkpoint alias or path."""
    if device is None:
        try:
            dev = next(model.parameters()).device
        except StopIteration:
            dev = torch.device("cpu")
    else:
        dev = torch.device(device)

    op = load_operator(checkpoint, device=dev)
    if isinstance(op, CanoConvOperator):
        return CanoConvOptimizer(
            model=model,
            op=op,
            lr=lr,
            weight_decay=weight_decay,
            refresh_every=refresh_every,
            device=dev,
        )

    if aux_betas is None:
        aux_betas = (0.9, 0.999) if op.opt_mode == "muon" else (0.9, 0.95)
    return CanoOptimizer(
        model=model,
        op=op,
        lr=lr,
        weight_decay=weight_decay,
        has_qk_norm=has_qk_norm,
        refresh_every=refresh_every,
        beta2_floor=beta2_floor,
        aux_betas=aux_betas,
        device=dev,
    )
