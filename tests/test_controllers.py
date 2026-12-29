"""Unit tests verifying strict loading, conservation, masks, NaN safety, and steps for all 12 bundled CANO controllers."""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import nn

from cano import CHECKPOINT_REGISTRY, list_checkpoints, load_operator, make_optimizer


class ToyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(16, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, 32),
            nn.GELU(),
            nn.Linear(32, 8),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ToyCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.Conv2d(8, 8, kernel_size=3, padding=1, groups=8, bias=False),
            nn.Conv2d(8, 16, kernel_size=1, bias=False),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.head = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def test_all_checkpoints_exist_and_load_strictly() -> None:
    ckpts = list_checkpoints()
    assert len(ckpts) == 12
    assert set(ckpts.keys()) == set(CHECKPOINT_REGISTRY.keys())
    sha_file = Path(__file__).resolve().parent.parent / "checkpoints" / "SHA256SUMS.txt"
    expected = {}
    for line in sha_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, fname = line.strip().split()
            expected[fname] = digest

    for alias, path in ckpts.items():
        assert path.is_file(), f"Missing checkpoint for {alias}: {path}"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual == expected[path.name], f"SHA-256 mismatch for {path.name}"
        op = load_operator(alias, device="cpu")
        assert not any(p.requires_grad for p in op.parameters())


def test_zero_sum_log_rate_conservation_and_ablation_masks() -> None:
    toks = torch.randn(6, 18)
    centred = (
        "adamw", "muon", "gru", "adamw_mat_only", "center_only",
        "muon_gru", "muon_mat_only", "aux_only", "muon_aux_only",
    )
    for alias in centred:
        op = load_operator(alias, device="cpu")
        ctrl, aux, _ = op(toks, None)
        geo_mean = ctrl[:, 0].log().mean().exp().item()
        assert abs(geo_mean - 1.0) < 1e-5, f"{alias} violated geometric-mean=1: {geo_mean}"
        if "mat_only" in alias or alias == "center_only":
            assert torch.allclose(aux, torch.ones_like(aux)), f"{alias} did not freeze aux to 1.0"
        if alias == "aux_only":
            assert torch.allclose(ctrl[:, 0], torch.ones_like(ctrl[:, 0]))
            assert torch.allclose(ctrl[:, 1], torch.full_like(ctrl[:, 1], 0.90))
            assert torch.allclose(ctrl[:, 2], torch.full_like(ctrl[:, 2], 0.95))
            assert torch.allclose(ctrl[:, 3], torch.ones_like(ctrl[:, 3]))
        if alias == "muon_aux_only":
            assert torch.allclose(ctrl[:, 0], torch.ones_like(ctrl[:, 0]))
            assert torch.allclose(ctrl[:, 1], torch.full_like(ctrl[:, 1], 0.95))
            assert torch.allclose(ctrl[:, 2], torch.zeros_like(ctrl[:, 2]))
            assert torch.allclose(ctrl[:, 3], torch.ones_like(ctrl[:, 3]))


def test_optimizer_steps_all_12_checkpoints_and_nan_guard() -> None:
    dedicated = (
        "adamw", "muon", "gru", "adamw_mat_only", "aux_only",
        "center_only", "indep_gru", "muon_gru", "muon_mat_only", "muon_aux_only",
    )
    for alias in dedicated:
        model = ToyMLP()
        opt = make_optimizer(model, checkpoint=alias, lr=1e-3, refresh_every=2, device="cpu")
        for _ in range(4):
            opt.zero_grad(set_to_none=True)
            loss = model(torch.randn(4, 16)).pow(2).mean()
            loss.backward()
            opt.step()
            assert torch.isfinite(loss)
        # Inject NaN specifically on a controller refresh step (step_idx == 4, refresh_every == 2)
        for p in model.parameters():
            p.grad = torch.full_like(p, float("nan"))
        opt.step()
        assert all(torch.isfinite(p).all() for p in model.parameters()), f"{alias} corrupted weights on NaN grad"
        assert opt.h_state is not None and torch.isfinite(opt.h_state).all(), f"{alias} corrupted h_state on NaN grad"
        # Verify one clean post-NaN step recovers cleanly
        opt.zero_grad(set_to_none=True)
        loss = model(torch.randn(4, 16)).pow(2).mean()
        loss.backward()
        opt.step()
        assert all(torch.isfinite(p).all() for p in model.parameters()), f"{alias} failed recovery after NaN grad"
        assert torch.isfinite(opt.h_state).all(), f"{alias} h_state non-finite after recovery"

    for alias in ("conv_adamw", "conv_muon"):
        model = ToyCNN()
        opt = make_optimizer(model, checkpoint=alias, lr=1e-3, refresh_every=2, device="cpu")
        for _ in range(4):
            opt.zero_grad(set_to_none=True)
            loss = model(torch.randn(4, 3, 12, 12)).pow(2).mean()
            loss.backward()
            opt.step()
            assert torch.isfinite(loss)
