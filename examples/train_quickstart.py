"""Quickstart example demonstrating CANO with AdamW, Muon, GRU+pooling, and Conv controllers."""
from __future__ import annotations

import argparse
import torch
from torch import nn

from cano import make_optimizer


def build_demo_model(kind: str) -> nn.Module:
    if kind == "cnn":
        return nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, 10),
        )
    return nn.Sequential(
        nn.Linear(32, 64),
        nn.GELU(),
        nn.Linear(64, 64),
        nn.GELU(),
        nn.Linear(64, 8),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal PyTorch training loop with CANO.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="adamw",
        choices=["adamw", "muon", "gru", "conv_adamw", "conv_muon"],
        help="Bundled CANO controller alias.",
    )
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    is_conv = args.checkpoint.startswith("conv_")
    model = build_demo_model("cnn" if is_conv else "mlp").to(device)
    opt = make_optimizer(
        model,
        checkpoint=args.checkpoint,
        lr=args.lr,
        weight_decay=0.01,
        refresh_every=10,
        device=device,
    )

    torch.manual_seed(0)
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        if is_conv:
            x = torch.randn(8, 3, 16, 16, device=device)
            y = torch.randint(0, 10, (8,), device=device)
            loss = nn.functional.cross_entropy(model(x), y)
        else:
            x = torch.randn(16, 32, device=device)
            y = torch.randn(16, 8, device=device)
            loss = nn.functional.mse_loss(model(x), y)
        loss.backward()
        opt.step()
        if step in (1, args.steps):
            print(f"[{args.checkpoint}] step={step:03d} loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
