"""Controlled LLM Pretraining & Component Decoupling Benchmark Driver for CANO.

Supports all six multi-scale decoders (0.21B--2.97B), extended 1.0x--2.0x static LR sweeps,
Static aux baselines, MetaAdamW compatibility checks, and all 10 bundled dedicated CANO
checkpoints (`full`, `gru`, `mat_only`, `aux_only`, `center_only`, `indep_gru`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cano.api import resolve_checkpoint
from cano.dedicated import CanoOperator, CanoOptimizer
from cano.modern_models import build_llama3, build_qwen3
from cano.spectral import partition_params
from cano.utils import FastBatchedMuon, TailWeightEMA, evaluate_lm, set_seed


def run_llm_arm(args, arch: str, arm: str, seed: int, device: torch.device) -> Dict:
    set_seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    seq_len = args.seq_len
    tr_arr = np.load(args.train_npy, mmap_mode="r").reshape(-1, seq_len)
    va_arr = np.load(args.val_npy, mmap_mode="r").reshape(-1, seq_len)

    if arch == "llama3_220m":
        model = build_llama3(vocab_size=50257, hidden_size=896, intermediate_size=2432, num_hidden_layers=20, num_attention_heads=14, num_key_value_heads=2, max_position_embeddings=seq_len).to(device)
        has_qkn = False
    elif arch == "llama32_1b":
        model = build_llama3(vocab_size=50257, hidden_size=2048, intermediate_size=8192, num_hidden_layers=16, num_attention_heads=32, num_key_value_heads=8, max_position_embeddings=seq_len).to(device)
        has_qkn = False
    elif arch == "qwen3_1b":
        model = build_qwen3(vocab_size=50257, hidden_size=1536, intermediate_size=4096, num_hidden_layers=28, num_attention_heads=12, num_key_value_heads=4, head_dim=128, max_position_embeddings=seq_len).to(device)
        has_qkn = True
    elif arch == "qwen3_06b_official":
        from transformers import Qwen3Config, Qwen3ForCausalLM
        cfg = Qwen3Config(
            vocab_size=151936, hidden_size=1024, intermediate_size=3072,
            num_hidden_layers=28, num_attention_heads=16, num_key_value_heads=8,
            head_dim=128, hidden_act="silu", max_position_embeddings=40960,
            rms_norm_eps=1e-6, rope_theta=1000000.0, tie_word_embeddings=True,
        )
        model = Qwen3ForCausalLM(cfg).to(device)
        has_qkn = True
    elif arch == "llama32_3b":
        model = build_llama3(vocab_size=50257, hidden_size=3072, intermediate_size=8192, num_hidden_layers=28, num_attention_heads=24, num_key_value_heads=8, max_position_embeddings=seq_len).to(device)
        has_qkn = False
    elif arch == "qwen3_3b":
        model = build_qwen3(vocab_size=50257, hidden_size=2048, intermediate_size=6144, num_hidden_layers=36, num_attention_heads=16, num_key_value_heads=8, head_dim=128, max_position_embeddings=seq_len).to(device)
        has_qkn = True
    else:
        raise ValueError(arch)

    n_params = sum(p.numel() for p in model.parameters())
    is_muon_family = "muon" in arm
    base_lr = args.muon_lr if is_muon_family else args.adamw_lr
    if "lr125" in arm:
        base_lr *= 1.25
    elif "lr150" in arm:
        base_lr *= 1.50
    elif "lr200" in arm:
        base_lr *= 2.00
    use_ema = arm.endswith("_ema")
    is_meta_adamw = arm.startswith("meta_adamw")

    if arm in ("adamw", "adamw_ema", "adamw_lr125_ema", "adamw_lr150_ema", "adamw_lr200_ema"):
        decay, nodecay, seen = [], [], set()
        for _, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            (decay if p.ndim >= 2 else nodecay).append(p)
        opt = torch.optim.AdamW(
            [dict(params=decay, lr=base_lr, weight_decay=args.wd), dict(params=nodecay, lr=base_lr, weight_decay=0.0)],
            betas=(0.9, 0.95),
            fused=(device.type == "cuda"),
        )
    elif arm in ("static_aux_adamw", "static_aux_adamw_ema"):
        mn, ag = partition_params(model, lr=base_lr, wd=args.wd)
        groups = [dict(params=[p for _, p in mn], lr=base_lr, weight_decay=args.wd, lr_mult=1.0)]
        for g in ag:
            mult = 1.40 if g.get("aux_kind") == "embed" else 1.25
            groups.append(dict(params=g["params"], lr=base_lr * mult, weight_decay=g["weight_decay"], lr_mult=mult))
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), fused=(device.type == "cuda"))
    elif arm in ("static_aux_muon", "static_aux_muon_ema"):
        mn, ag = partition_params(model, lr=base_lr, wd=args.wd)
        opt = FastBatchedMuon(mn, ag, lr=base_lr, weight_decay=args.wd, device=device)
        for g in opt.param_groups:
            if g.get("use_muon"):
                g["lr_mult"] = 1.0
            else:
                g["lr_mult"] = 1.25 if g.get("aux_kind") == "embed" else 1.15
                g["lr"] = base_lr * g["lr_mult"]
    elif arm in ("muon_bmm", "muon_bmm_ema", "muon_lr125_ema", "muon_lr150_ema", "muon_lr200_ema"):
        mn, ag = partition_params(model, lr=base_lr, wd=args.wd)
        opt = FastBatchedMuon(mn, ag, lr=base_lr, weight_decay=args.wd, device=device)
    elif is_meta_adamw:
        ma_root = os.path.abspath(args.meta_adamw_repo)
        if ma_root not in sys.path:
            sys.path.insert(0, ma_root)
        from experiments.meta_adamw import MetaAdamW
        opt = MetaAdamW(
            model.parameters(),
            lr=base_lr, betas=(0.9, 0.95), weight_decay=args.wd,
            feature_dim=6, attn_hidden_dim=16, attn_layers=2, attn_heads=6,
            meta_update_freq=200, meta_lr=1e-4, total_steps=args.max_steps,
            model=model, group_strategy="fine_grained", feature_version="basic",
            include_time_step=True, use_v_norms=True, meta_objective="gradient",
        )
    elif arm.startswith("cano_"):
        # Map arm names (e.g. cano_adamw_ema, cano_muon_gru_ema, cano_adamw_mat_only_ema) to registry aliases
        alias_map = {
            "cano_adamw": "adamw",
            "cano_muon": "muon",
            "cano_adamw_gru": "gru",
            "cano_adamw_mat_only": "adamw_mat_only",
            "cano_adamw_aux_only": "aux_only",
            "cano_adamw_center_only": "center_only",
            "cano_adamw_indep_gru": "indep_gru",
            "cano_muon_gru": "muon_gru",
            "cano_muon_mat_only": "muon_mat_only",
            "cano_muon_aux_only": "muon_aux_only",
        }
        key = arm[:-4] if arm.endswith("_ema") else arm
        if key not in alias_map:
            raise ValueError(f"Unknown CANO arm: {arm}")
        ckpt_p = resolve_checkpoint(alias_map[key])
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        op = CanoOperator(**ck["op_kwargs"])
        op.load_state_dict(ck["state_dict"], strict=True)
        aux_b = (0.9, 0.999) if is_muon_family else (0.9, 0.95)
        opt = CanoOptimizer(
            model, op, lr=base_lr, weight_decay=args.wd, has_qk_norm=has_qkn,
            refresh_every=50, beta2_floor=0.95, aux_betas=aux_b, device=device,
        )
    else:
        raise ValueError(arm)

    tail_ema = TailWeightEMA(model, start_step=int(0.70 * args.max_steps), update_every=5, decay=0.985) if use_ema else None
    rng = np.random.default_rng(seed)
    n_train = len(tr_arr)
    curve, eval_t = [], 0.0
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    model.train()

    for step in range(1, args.max_steps + 1):
        if step <= args.warmup:
            clr = base_lr * (step / max(1, args.warmup))
        else:
            prog = (step - args.warmup) / max(1, args.max_steps - args.warmup)
            clr = base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        if hasattr(opt, "set_schedule_lr"):
            opt.set_schedule_lr(clr)
        else:
            for g in opt.param_groups:
                g["lr"] = clr * g.get("lr_mult", 1.0)

        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            idx = rng.integers(0, n_train, size=args.batch_size)
            ids = torch.from_numpy(np.asarray(tr_arr[idx], dtype=np.int64)).to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                loss = model(input_ids=ids, labels=ids).loss / float(args.grad_accum)
            loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(gn):
            opt.step()
            if tail_ema is not None:
                tail_ema.update(step)

        if is_meta_adamw and step > args.warmup and (step % opt.meta_update_freq == 0):
            def _ma_loss_fn(m, b):
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    return m(input_ids=b, labels=b).loss
            i1 = rng.integers(0, n_train, size=min(4, args.batch_size))
            i2 = rng.integers(0, n_train, size=min(4, args.batch_size))
            b1 = torch.from_numpy(np.asarray(tr_arr[i1], dtype=np.int64)).to(device, non_blocking=True)
            b2 = torch.from_numpy(np.asarray(tr_arr[i2], dtype=np.int64)).to(device, non_blocking=True)
            opt.update_attention(model, b1, b2, _ma_loss_fn)

        late_start = int(0.70 * args.max_steps)
        in_late = (args.late_eval_every > 0) and (step >= late_start)
        do_eval = (step % args.eval_every == 0) or (in_late and (step % args.late_eval_every == 0)) or (step == args.max_steps)
        if do_eval:
            if device.type == "cuda":
                torch.cuda.synchronize()
            tw = time.time() - t0 - eval_t
            te0 = time.time()
            sw = tail_ema.swap_in() if tail_ema is not None else False
            vl, ppl = evaluate_lm(model, va_arr, args.batch_size, args.val_batches, device)
            if sw:
                tail_ema.swap_out()
            if device.type == "cuda":
                torch.cuda.synchronize()
            eval_t += time.time() - te0
            curve.append([step, round(vl, 5), round(ppl, 3), round(tw, 2)])
            print(f"[{arch} s={seed} | {arm}] step={step:5d}/{args.max_steps} ppl={ppl:.3f} wall={tw/60:.1f}m", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize()
    tw = time.time() - t0 - eval_t
    peak_gb = round(torch.cuda.max_memory_allocated(device) / 1e9, 2) if device.type == "cuda" else 0.0
    return dict(
        arch=arch, arm=arm, seed=seed, n_params=n_params, base_lr=base_lr, use_ema=use_ema,
        max_steps=args.max_steps, peak_vram_gb=peak_gb,
        final_loss=curve[-1][1], final_ppl=curve[-1][2], wall=round(tw, 2), curve=curve,
    )


def main():
    ap = argparse.ArgumentParser(description="Controlled LLM pretraining and decoupling benchmark for CANO.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--train-npy", required=True)
    ap.add_argument("--val-npy", required=True)
    ap.add_argument("--arch", choices=["llama3_220m", "qwen3_06b_official", "qwen3_1b", "llama32_1b", "qwen3_3b", "llama32_3b"], default="llama32_1b")
    ap.add_argument("--arms", nargs="+", default=["adamw_ema", "cano_adamw_ema", "muon_bmm_ema", "cano_muon_ema"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[300])
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--adamw-lr", type=float, default=3e-4)
    ap.add_argument("--muon-lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--max-steps", type=int, default=10000)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--late-eval-every", type=int, default=0)
    ap.add_argument("--val-batches", type=int, default=32)
    ap.add_argument("--meta-adamw-repo", default="MetaAdamW")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    os.makedirs(args.out_dir, exist_ok=True)
    for sd in args.seeds:
        for arm in args.arms:
            out_fp = os.path.join(args.out_dir, f"{args.arch}__{arm}__s{sd}.json")
            if os.path.exists(out_fp):
                print(f"[SKIP] {out_fp}", flush=True)
                continue
            res = run_llm_arm(args, args.arch, arm, sd, device)
            with open(out_fp, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2)
            print(f"SAVED {out_fp}: ppl={res['final_ppl']:.3f} wall={res['wall']/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
