"""Exclusive-GPU Isolated Step-Latency Micro-Benchmark for ICML 2027 Audit.

Eliminates shared-node timing jitter (e.g. negative overhead artifacts like -4.51%) by
running warmup + timed steps back-to-back on a single isolated H200 GPU with explicit
`torch.cuda.synchronize()` barriers per step and reporting mean ± std ms/step & % overhead.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch

from .eval_all_v6_suite import set_seed
from .modern_models import build_llama3
from .train_v7_dedicated import CanoV7DedicatedOperator, DedicatedCanoV7Optimizer
from .v6_spectral import partition_v6_params
from .v61_bench import FastBatchedV61Muon


def build_arch(arch: str, seq_len: int, device: torch.device):
    if arch == "qwen3_06b_official":
        from transformers import Qwen3Config, Qwen3ForCausalLM
        cfg = Qwen3Config(
            vocab_size=151936, hidden_size=1024, intermediate_size=3072,
            num_hidden_layers=28, num_attention_heads=16, num_key_value_heads=8,
            head_dim=128, hidden_act="silu", max_position_embeddings=40960,
            rms_norm_eps=1e-6, rope_theta=1000000.0, tie_word_embeddings=True,
        )
        return Qwen3ForCausalLM(cfg).to(device), True, 151936
    if arch == "llama32_1b":
        m = build_llama3(
            vocab_size=50257, hidden_size=2048, intermediate_size=8192,
            num_hidden_layers=16, num_attention_heads=32, num_key_value_heads=8,
            max_position_embeddings=seq_len,
        ).to(device)
        return m, False, 50257
    raise ValueError(arch)


def time_arm(arch: str, arm: str, args, device: torch.device) -> Dict:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    set_seed(300)

    model, has_qkn, vocab = build_arch(arch, args.seq_len, device)
    n_params = sum(p.numel() for p in model.parameters())
    is_muon = "muon" in arm
    lr = args.muon_lr if is_muon else args.adamw_lr

    if arm == "adamw":
        decay, nodecay, seen = [], [], set()
        for _, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            (decay if p.ndim >= 2 else nodecay).append(p)
        opt = torch.optim.AdamW([dict(params=decay, lr=lr, weight_decay=0.01), dict(params=nodecay, lr=lr, weight_decay=0.0)], betas=(0.9, 0.95), fused=True)
    elif arm == "muon_bmm":
        mn, ag = partition_v6_params(model, lr=lr, wd=0.01)
        opt = FastBatchedV61Muon(mn, ag, lr=lr, weight_decay=0.01, device=device)
    elif arm in ("v7_ded_adamw", "v7_ded_muon"):
        ckpt_p = args.v7_ded_muon_ckpt if is_muon else args.v7_ded_adamw_ckpt
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        op = CanoV7DedicatedOperator(**ck["op_kwargs"])
        op.load_state_dict(ck["state_dict"])
        aux_b = (0.9, 0.999) if is_muon else (0.9, 0.95)
        opt = DedicatedCanoV7Optimizer(model, op, lr=lr, weight_decay=0.01, has_qk_norm=has_qkn, refresh_every=50, beta2_floor=0.95, aux_betas=aux_b, device=device)
    elif arm == "meta_adamw":
        ma_root = os.path.abspath(args.meta_adamw_repo)
        if ma_root not in sys.path:
            sys.path.insert(0, ma_root)
        from experiments.meta_adamw import MetaAdamW
        opt = MetaAdamW(
            model.parameters(),
            lr=lr, betas=(0.9, 0.95), weight_decay=0.01,
            feature_dim=6, attn_hidden_dim=16, attn_layers=2, attn_heads=6,
            meta_update_freq=200, meta_lr=1e-4, total_steps=10000,
            model=model, group_strategy="fine_grained", feature_version="basic",
            include_time_step=True, use_v_norms=True, meta_objective="gradient",
        )
    else:
        raise ValueError(arm)

    # Pre-allocate deterministic input batches on GPU so data loading jitter is strictly zero
    g = torch.Generator(device=device).manual_seed(42)
    fixed_batches = [torch.randint(0, vocab, (args.batch_size, args.seq_len), generator=g, device=device) for _ in range(args.grad_accum)]

    model.train()
    step_ms: List[float] = []
    total_steps = args.warmup_steps + args.timed_steps
    for s in range(1, total_steps + 1):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        for bi in range(args.grad_accum):
            ids = fixed_batches[bi]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, labels=ids).loss / float(args.grad_accum)
            loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(gn):
            opt.step()
        if arm == "meta_adamw" and s > args.warmup_steps and ((s - args.warmup_steps) % 200 == 0):
            def _lf(m, b):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    return m(input_ids=b, labels=b).loss
            opt.update_attention(model, fixed_batches[0][:4], fixed_batches[1][:4], _lf)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0
        if s > args.warmup_steps:
            step_ms.append(dt)

    arr = np.asarray(step_ms, dtype=np.float64)
    res = dict(
        arch=arch, arm=arm, n_params=n_params,
        warmup_steps=args.warmup_steps, timed_steps=args.timed_steps,
        mean_ms=round(float(arr.mean()), 3),
        std_ms=round(float(arr.std()), 3),
        median_ms=round(float(np.median(arr)), 3),
        p95_ms=round(float(np.percentile(arr, 95)), 3),
        peak_vram_gb=round(torch.cuda.max_memory_allocated(device) / 1e9, 2),
        gpu_name=torch.cuda.get_device_name(device),
    )
    print(f"[TIMING {arch} | {arm:12s}] mean={res['mean_ms']:.2f}±{res['std_ms']:.2f}ms med={res['median_ms']:.2f}ms vram={res['peak_vram_gb']:.2f}GB", flush=True)
    del model, opt, fixed_batches
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--archs", nargs="+", default=["qwen3_06b_official", "llama32_1b"])
    ap.add_argument("--arms", nargs="+", default=["adamw", "v7_ded_adamw", "muon_bmm", "v7_ded_muon", "meta_adamw"])
    ap.add_argument("--warmup-steps", type=int, default=40)
    ap.add_argument("--timed-steps", type=int, default=200)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--adamw-lr", type=float, default=3e-4)
    ap.add_argument("--muon-lr", type=float, default=1e-3)
    ap.add_argument("--v7-ded-adamw-ckpt", default="runs/icml_audit/v7_dedicated/cano_v7_ded_adamw_full.pt")
    ap.add_argument("--v7-ded-muon-ckpt", default="runs/icml_audit/v7_dedicated/cano_v7_ded_muon_full.pt")
    ap.add_argument("--meta-adamw-repo", default="data/ai4s_real_conv/MetaAdamW")
    args = ap.parse_args()

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    out = []
    for arch in args.archs:
        for arm in args.arms:
            try:
                out.append(time_arm(arch, arm, args, device))
            except Exception as e:
                print(f"[TIMING ERROR {arch} | {arm}] {type(e).__name__}: {e}", flush=True)
                out.append(dict(arch=arch, arm=arm, status="failed", error_type=type(e).__name__, error=str(e)[:400]))
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"SAVED {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
