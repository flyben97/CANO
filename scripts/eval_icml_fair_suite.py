"""ICML Reviewer-Proof Fair Controlled Evaluation Suite:
  1. `vision5_fixed`: Re-run all 5 Classic Vision CNNs with FIXED bias grouping
     (`aux_kind="norm"`), comparing `adamw`, `adamw_ema`, `v65_adamw`, `muon_bmm`, `muon_bmm_ema`, `v65_muon`.
  2. `mace_fair_3seed`: Complete 3-seed paired Official ScaleShiftMACE-Large (4k steps)
     for `adamw_ema` (s301, s302), `muon_bmm_ema` (s301, s302), `v65_adamw_noema` (s300, s301, s302).
  3. `llm_1b_decouple`: On `Llama-3.2-1B` or `Qwen3-1B` (10k, FineWeb-Edu), run:
     - `cano_adamw_noema` (CANO-AdamW with ZERO TailEMA)
     - `adamw_lr125_ema`  (Matched higher global LR 1.25x + TailEMA)
     - `muon_lr125_ema`   (Matched higher global LR 1.25x + TailEMA)
     - `v7_full_adamw_ema`, `v7_gru_adamw_ema`, `v7_full_muon_ema`, `v7_gru_muon_ema`
  4. `v7_220m_3seed`: 3-seed paired evaluation on strictly unseen FineWeb-Edu Llama-3 220M (5k)
     comparing `adamw`, `adamw_ema`, `v7_full_adamw`, `v7_full_adamw_ema`, `v7_gru_adamw_ema`,
     `muon_bmm`, `muon_bmm_ema`, `v7_full_muon`, `v7_full_muon_ema`, `v7_gru_muon_ema`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

from .eval_all_v6_suite import CLASSIC_VIS_NAMES, run_classic_vis, set_seed
from .eval_ai4s_suite import _build_mace_batch, _cosine_lr, _load_md17_subset
from .eval_qwen3_fineweb import TailWeightEMA
from .eval_scale_llm import evaluate_lm
from .modern_models import build_llama3, build_qwen3
from .train_v7_ablation import CanoV7Operator, ZeroCloneCanoV7Optimizer
from .train_v7_dedicated import CanoV7DedicatedOperator, DedicatedCanoV7Optimizer
from .v6_spectral import partition_v6_params
from .v6_universal import CanoV6UniversalOperator
from .v61_bench import FastBatchedV61Muon
from .v65_mace_fix import SmoothCanoV65AdamW


def run_vision5_fixed(args, device: torch.device):
    ckpts = dict(
        v6_muon=args.muon_ckpt,
        v6_adamw=args.adamw_ckpt,
        v6_univ=args.univ_ckpt,
    )
    arms = ["adamw", "adamw_ema", "v65_adamw_fair", "v65_adamw", "muon_bmm", "muon_bmm_ema", "v65_muon"]
    os.makedirs(args.out_dir, exist_ok=True)
    for task in CLASSIC_VIS_NAMES:
        for arm in arms:
            out_fp = os.path.join(args.out_dir, f"{task}__{arm}.json")
            if os.path.exists(out_fp):
                print(f"[SKIP] {out_fp}", flush=True)
                continue
            print(f">>> [vision5_fixed] {task} | {arm} <<<", flush=True)
            res = run_classic_vis(task, arm, args.seed, args, ckpts, device)
            res["bias_grouping_fixed"] = True
            with open(out_fp, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2)
            print(f"SAVED {out_fp}: final={res['final_metric']:.2f}% best={res['best_metric']:.2f}% wall={res['wall']:.1f}s", flush=True)


def run_mace_one(ai4s_dir: str, arm: str, seed: int, adamw_ckpt: str, device: torch.device) -> Dict:
    from e3nn import o3
    from mace.modules import ScaleShiftMACE
    from mace.modules.blocks import RealAgnosticInteractionBlock, RealAgnosticResidualInteractionBlock

    npz_path = os.path.join(ai4s_dir, "md17_aspirin.npz")
    z_np, R_tr, E_tr, F_tr, R_va, E_va, F_va = _load_md17_subset(npz_path, n_train=1000, n_val=300, seed=42)
    unique_z = sorted(list({int(v) for v in z_np}))
    r_max = 5.0
    R_tr_t, E_tr_t, F_tr_t = torch.from_numpy(R_tr).to(device), torch.from_numpy(E_tr).to(device), torch.from_numpy(F_tr).to(device)
    R_va_t, E_va_t, F_va_t = torch.from_numpy(R_va).to(device), torch.from_numpy(E_va).to(device), torch.from_numpy(F_va).to(device)
    with torch.no_grad():
        d0 = torch.linalg.vector_norm(R_tr_t[:64].unsqueeze(2) - R_tr_t[:64].unsqueeze(1), dim=-1)
        avg_nbr = float(((d0 <= r_max) & (d0 > 1e-6)).sum(dim=-1).float().mean().item())
        f_rms = float(F_tr_t.pow(2).mean().sqrt().item())

    set_seed(seed)
    model = ScaleShiftMACE(
        r_max=r_max, num_bessel=8, num_polynomial_cutoff=5, max_ell=3,
        interaction_cls=RealAgnosticResidualInteractionBlock,
        interaction_cls_first=RealAgnosticInteractionBlock,
        num_interactions=2, num_elements=len(unique_z),
        hidden_irreps=o3.Irreps("128x0e + 128x1o"), MLP_irreps=o3.Irreps("32x0e"),
        atomic_energies=np.zeros(len(unique_z), dtype=np.float64),
        avg_num_neighbors=avg_nbr, atomic_numbers=unique_z, correlation=3,
        gate=F.silu, atomic_inter_scale=f_rms, atomic_inter_shift=0.0,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    lr, wd, bs, max_steps, warmup, eval_every = 4e-3, 1e-4, 16, 4000, 200, 400

    use_ema = arm.endswith("_ema")
    if arm in ("adamw", "adamw_ema", "adamw_lr125_ema"):
        use_lr = lr * 1.25 if "lr125" in arm else lr
        opt = torch.optim.AdamW(model.parameters(), lr=use_lr, weight_decay=wd, fused=(device.type == "cuda"))
    elif arm in ("muon_bmm", "muon_bmm_ema"):
        use_lr = lr
        mn, ag = partition_v6_params(model, lr=use_lr, wd=wd)
        opt = FastBatchedV61Muon(mn, ag, lr=use_lr, weight_decay=wd, device=device)
    elif arm in ("v65_adamw_noema", "v65_adamw_ema"):
        use_lr = lr
        ck = torch.load(adamw_ckpt, map_location="cpu", weights_only=False)
        op = CanoV6UniversalOperator(**ck["op_kwargs"])
        op.load_state_dict(ck["state_dict"])
        opt = SmoothCanoV65AdamW(
            model, op, lr=lr, weight_decay=wd, has_qk_norm=False, refresh_every=50,
            device=device, disable_mars=True, beta2_floor=0.995, lr_scale=1.0,
        )
    else:
        raise ValueError(arm)

    tail_ema = TailWeightEMA(model, start_step=int(0.70 * max_steps), update_every=5, decay=0.985) if use_ema else None
    rng = np.random.default_rng(seed)

    def _eval():
        model.eval()
        f_errs, tot_l = [], []
        for s in range(0, len(R_va_t), 32):
            rb = R_va_t[s : s + 32].clone().detach().requires_grad_(True)
            eb, fb = E_va_t[s : s + 32], F_va_t[s : s + 32]
            out = model(_build_mace_batch(z_np, rb, unique_z, r_max), training=False, compute_force=True)
            pe, pf = out["energy"], out["forces"].reshape_as(fb)
            tot_l.append(float((F.huber_loss(pe, eb, delta=0.05) + 100.0 * F.huber_loss(pf, fb, delta=0.05)).item()))
            f_errs.append((pf - fb).abs().detach())
        model.train()
        return float(np.mean(tot_l)), float(torch.cat(f_errs).mean().item() * 1000.0)

    curve, eval_t = [], 0.0
    torch.cuda.synchronize()
    t0 = time.time()
    model.train()
    for step in range(1, max_steps + 1):
        clr = _cosine_lr(step, max_steps, warmup, use_lr)
        if hasattr(opt, "set_schedule_lr"):
            opt.set_schedule_lr(clr)
        else:
            for g in opt.param_groups:
                g["lr"] = clr
        idx = rng.integers(0, len(R_tr_t), size=bs)
        rb = R_tr_t[idx].clone().detach().requires_grad_(True)
        eb, fb = E_tr_t[idx], F_tr_t[idx]
        opt.zero_grad(set_to_none=True)
        out = model(_build_mace_batch(z_np, rb, unique_z, r_max), training=True, compute_force=True)
        loss = F.huber_loss(out["energy"], eb, delta=0.05) + 100.0 * F.huber_loss(out["forces"].reshape_as(fb), fb, delta=0.05)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        if torch.isfinite(gn):
            opt.step()
            if tail_ema is not None:
                tail_ema.update(step)
        if step % eval_every == 0 or step == max_steps:
            torch.cuda.synchronize()
            tw = time.time() - t0 - eval_t
            te0 = time.time()
            sw = tail_ema.swap_in() if tail_ema is not None else False
            vl, fmae = _eval()
            if sw:
                tail_ema.swap_out()
            torch.cuda.synchronize()
            eval_t += time.time() - te0
            curve.append([step, round(vl, 5), round(fmae, 3), round(tw, 2)])
            print(f"[MACE s={seed} | {arm}] step={step:4d}/{max_steps} fMAE={fmae:.2f} meV/A wall={tw:.1f}s", flush=True)

    torch.cuda.synchronize()
    tw = time.time() - t0 - eval_t
    return dict(
        task="mace_large_md17", arm=arm, seed=seed, n_params=n_params, max_steps=max_steps,
        final_loss=curve[-1][1], final_metric=curve[-1][2], best_metric=min(c[2] for c in curve),
        wall=round(tw, 2), curve=curve,
    )


def run_llm_arm(args, arch: str, arm: str, seed: int, device: torch.device) -> Dict:
    set_seed(seed)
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
            vocab_size=151936,
            hidden_size=1024,
            intermediate_size=3072,
            num_hidden_layers=28,
            num_attention_heads=16,
            num_key_value_heads=8,
            head_dim=128,
            hidden_act="silu",
            max_position_embeddings=40960,
            rms_norm_eps=1e-6,
            rope_theta=1000000.0,
            tie_word_embeddings=True,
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
        opt = torch.optim.AdamW([dict(params=decay, lr=base_lr, weight_decay=args.wd), dict(params=nodecay, lr=base_lr, weight_decay=0.0)], betas=(0.9, 0.95), fused=True)
    elif arm in ("static_aux_adamw", "static_aux_adamw_ema"):
        # Static tuned (lr_matrix=1.0x, lr_embed=1.40x, lr_norm=1.25x) baseline — ZERO dynamic operator!
        mn, ag = partition_v6_params(model, lr=base_lr, wd=args.wd)
        groups = [dict(params=[p for _, p in mn], lr=base_lr, weight_decay=args.wd, lr_mult=1.0)]
        for g in ag:
            mult = 1.40 if g.get("aux_kind") == "embed" else 1.25
            groups.append(dict(params=g["params"], lr=base_lr * mult, weight_decay=g["weight_decay"], lr_mult=mult))
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), fused=True)
    elif arm in ("static_aux_muon", "static_aux_muon_ema"):
        # Static tuned (lr_matrix=1.0x, lr_embed=1.25x, lr_norm=1.15x) Muon baseline — ZERO dynamic operator!
        mn, ag = partition_v6_params(model, lr=base_lr, wd=args.wd)
        opt = FastBatchedV61Muon(mn, ag, lr=base_lr, weight_decay=args.wd, device=device)
        for g in opt.param_groups:
            if g.get("use_muon"):
                g["lr_mult"] = 1.0
            else:
                g["lr_mult"] = 1.25 if g.get("aux_kind") == "embed" else 1.15
                g["lr"] = base_lr * g["lr_mult"]
    elif arm in ("muon_bmm", "muon_bmm_ema", "muon_lr125_ema", "muon_lr150_ema", "muon_lr200_ema"):
        mn, ag = partition_v6_params(model, lr=base_lr, wd=args.wd)
        opt = FastBatchedV61Muon(mn, ag, lr=base_lr, weight_decay=args.wd, device=device)
    elif is_meta_adamw:
        import sys
        ma_root = os.path.abspath(args.meta_adamw_repo)
        if ma_root not in sys.path:
            sys.path.insert(0, ma_root)
        from experiments.meta_adamw import MetaAdamW
        # IMPORTANT: Official MetaAdamW._calc_grads_temp zips `model.named_parameters()`
        # positionally with `self.all_params`, so pass `model.parameters()` in exact model order!
        opt = MetaAdamW(
            model.parameters(),
            lr=base_lr, betas=(0.9, 0.95), weight_decay=args.wd,
            feature_dim=6, attn_hidden_dim=16, attn_layers=2, attn_heads=6,
            meta_update_freq=200, meta_lr=1e-4, total_steps=args.max_steps,
            model=model, group_strategy="fine_grained", feature_version="basic",
            include_time_step=True, use_v_norms=True, meta_objective="gradient",
        )
    elif arm == "cano_adamw_noema":
        ck = torch.load(args.adamw_ckpt, map_location="cpu", weights_only=False)
        op = CanoV6UniversalOperator(**ck["op_kwargs"])
        op.load_state_dict(ck["state_dict"])
        opt = SmoothCanoV65AdamW(model, op, lr=base_lr, weight_decay=args.wd, has_qk_norm=has_qkn, refresh_every=50, device=device, disable_mars=True, beta2_floor=0.95, lr_scale=1.0)
    elif arm.startswith("v7_full_") or arm.startswith("v7_gru_"):
        ckpt_p = args.v7_full_ckpt if arm.startswith("v7_full_") else args.v7_gru_ckpt
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        op = CanoV7Operator(**ck["op_kwargs"])
        op.load_state_dict(ck["state_dict"])
        omode = "muon" if is_muon_family else "adamw"
        opt = ZeroCloneCanoV7Optimizer(model, op, omode, lr=base_lr, weight_decay=args.wd, has_qk_norm=has_qkn, refresh_every=50, beta2_floor=0.95, device=device)
    elif arm.startswith("v7_ded_"):
        if "indep_gru" in arm:
            ckpt_p = args.v7_ded_indep_gru_ckpt
        elif "center_only" in arm:
            ckpt_p = args.v7_ded_center_only_ckpt
        elif "mat_only" in arm:
            ckpt_p = args.v7_ded_muon_mat_only_ckpt if is_muon_family else args.v7_ded_adamw_mat_only_ckpt
        elif "aux_only" in arm:
            ckpt_p = args.v7_ded_muon_aux_only_ckpt if is_muon_family else args.v7_ded_aux_only_ckpt
        elif "gru" in arm:
            ckpt_p = args.v7_ded_muon_gru_ckpt if is_muon_family else args.v7_ded_adamw_gru_ckpt
        else:
            ckpt_p = args.v7_ded_muon_ckpt if is_muon_family else args.v7_ded_adamw_ckpt
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        op = CanoV7DedicatedOperator(**ck["op_kwargs"])
        op.load_state_dict(ck["state_dict"])
        aux_b = (0.9, 0.999) if is_muon_family else (0.9, 0.95)
        opt = DedicatedCanoV7Optimizer(model, op, lr=base_lr, weight_decay=args.wd, has_qk_norm=has_qkn, refresh_every=50, beta2_floor=0.95, aux_betas=aux_b, device=device)
    else:
        raise ValueError(arm)

    tail_ema = TailWeightEMA(model, start_step=int(0.70 * args.max_steps), update_every=5, decay=0.985) if use_ema else None
    rng = np.random.default_rng(seed)
    n_train = len(tr_arr)
    curve, eval_t = [], 0.0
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
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, labels=ids).loss / float(args.grad_accum)
            loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(gn):
            opt.step()
            if tail_ema is not None:
                tail_ema.update(step)

        if is_meta_adamw and step > args.warmup and (step % opt.meta_update_freq == 0):
            def _ma_loss_fn(m, b):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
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
            torch.cuda.synchronize()
            tw = time.time() - t0 - eval_t
            te0 = time.time()
            sw = tail_ema.swap_in() if tail_ema is not None else False
            vl, ppl = evaluate_lm(model, va_arr, args.batch_size, args.val_batches, device)
            if sw:
                tail_ema.swap_out()
            torch.cuda.synchronize()
            eval_t += time.time() - te0
            curve.append([step, round(vl, 5), round(ppl, 3), round(tw, 2)])
            print(f"[{arch} s={seed} | {arm}] step={step:5d}/{args.max_steps} ppl={ppl:.3f} wall={tw/60:.1f}m", flush=True)

    torch.cuda.synchronize()
    tw = time.time() - t0 - eval_t
    return dict(
        arch=arch, arm=arm, seed=seed, n_params=n_params, base_lr=base_lr, use_ema=use_ema,
        max_steps=args.max_steps, peak_vram_gb=round(torch.cuda.max_memory_allocated(device) / 1e9, 2),
        final_loss=curve[-1][1], final_ppl=curve[-1][2], wall=round(tw, 2), curve=curve,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["vision5_fixed", "mace_fair_3seed", "llm_suite"], required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--data-root", default="data/vision")
    ap.add_argument("--ai4s-dir", default="data/ai4s")
    ap.add_argument("--train-npy", default="")
    ap.add_argument("--val-npy", default="")
    ap.add_argument("--muon-ckpt", default="runs/cano_v6/meta_base/cano_v6_base.pt")
    ap.add_argument("--adamw-ckpt", default="runs/cano_v6/adamw_base/cano_v6_adamw_base.pt")
    ap.add_argument("--univ-ckpt", default="runs/cano_v6/universal_base/cano_v6_universal.pt")
    ap.add_argument("--v7-full-ckpt", default="runs/cano_v7/meta_ablation/cano_v7_full_attn.pt")
    ap.add_argument("--v7-gru-ckpt", default="runs/cano_v7/meta_ablation/cano_v7_gru_only.pt")
    ap.add_argument("--v7-ded-adamw-ckpt", default="runs/icml_audit/v7_dedicated/cano_v7_ded_adamw_full.pt")
    ap.add_argument("--v7-ded-adamw-gru-ckpt", default="runs/icml_audit/v7_dedicated/cano_v7_ded_adamw_gru.pt")
    ap.add_argument("--v7-ded-indep-gru-ckpt", default="runs/icml_audit/v7_dedicated/cano_v7_ded_adamw_indep_gru.pt")
    ap.add_argument("--v7-ded-center-only-ckpt", default="runs/icml_audit/v7_dedicated/cano_v7_ded_adamw_center_only.pt")
    ap.add_argument("--v7-ded-aux-only-ckpt", default="runs/icml_audit/v7_dedicated/cano_v7_ded_adamw_aux_only.pt")
    ap.add_argument("--v7-ded-adamw-mat-only-ckpt", default="runs/icml_audit/v7_dedicated/cano_v7_ded_adamw_mat_only.pt")
    ap.add_argument("--v7-ded-muon-mat-only-ckpt", default="runs/icml_audit/v7_dedicated/cano_v7_ded_muon_mat_only.pt")
    ap.add_argument("--v7-ded-muon-aux-only-ckpt", default="runs/icml_audit/v7_dedicated/cano_v7_ded_muon_aux_only.pt")
    ap.add_argument("--v7-ded-muon-ckpt", default="runs/icml_audit/v7_dedicated/cano_v7_ded_muon_full.pt")
    ap.add_argument("--v7-ded-muon-gru-ckpt", default="runs/icml_audit/v7_dedicated/cano_v7_ded_muon_gru.pt")
    ap.add_argument("--meta-adamw-repo", default="data/ai4s_real_conv/MetaAdamW")
    ap.add_argument("--arch", default="llama3_220m")
    ap.add_argument("--arms", nargs="+", default=["adamw", "adamw_ema"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[300])
    ap.add_argument("--seed", type=int, default=300)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--adamw-lr", type=float, default=3e-4)
    ap.add_argument("--muon-lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--max-steps", type=int, default=5000)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--late-eval-every", type=int, default=0)
    ap.add_argument("--val-batches", type=int, default=32)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.makedirs(args.out_dir, exist_ok=True)

    if args.mode == "vision5_fixed":
        run_vision5_fixed(args, device)
    elif args.mode == "mace_fair_3seed":
        specs = [
            ("adamw_ema", 301), ("adamw_ema", 302),
            ("muon_bmm_ema", 301), ("muon_bmm_ema", 302),
            ("adamw_lr125_ema", 300), ("adamw_lr125_ema", 301), ("adamw_lr125_ema", 302),
            ("v65_adamw_noema", 300), ("v65_adamw_noema", 301), ("v65_adamw_noema", 302),
        ]
        for arm, sd in specs:
            out_fp = os.path.join(args.out_dir, f"mace_large_md17__{arm}__s{sd}.json")
            if os.path.exists(out_fp):
                print(f"[SKIP] {out_fp}", flush=True)
                continue
            res = run_mace_one(args.ai4s_dir, arm, sd, args.adamw_ckpt, device)
            with open(out_fp, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2)
            print(f"SAVED {out_fp}: final={res['final_metric']:.2f} best={res['best_metric']:.2f} wall={res['wall']:.1f}s", flush=True)
    elif args.mode == "llm_suite":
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
