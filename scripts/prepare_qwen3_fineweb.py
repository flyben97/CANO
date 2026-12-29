"""Retokenize verified leak-free FineWeb-Edu GPT-2 token arrays with the official Qwen3-0.6B tokenizer.

Preserves the exact verified document-level train/val split from fineweb_edu_1b_train_1024.npy
and fineweb_edu_val_1024.npy while using the genuine 151,936-vocab Qwen3 tokenizer (stored as int32).
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np


_GPT2_TOK = None
_QWEN3_TOK = None


def _init_worker(gpt2_dir: str, qwen3_dir: str):
    global _GPT2_TOK, _QWEN3_TOK
    from transformers import AutoTokenizer

    _GPT2_TOK = AutoTokenizer.from_pretrained(gpt2_dir, use_fast=True, local_files_only=True)
    _QWEN3_TOK = AutoTokenizer.from_pretrained(qwen3_dir, use_fast=True, local_files_only=True)


def _convert_chunk(rows_u16: np.ndarray) -> np.ndarray:
    eos_id = _QWEN3_TOK.eos_token_id
    out = []
    texts = _GPT2_TOK.batch_decode(rows_u16.tolist(), skip_special_tokens=False)
    enc = _QWEN3_TOK(texts, add_special_tokens=False, return_attention_mask=False)["input_ids"]
    for ids in enc:
        out.extend(ids)
        if eos_id is not None:
            out.append(eos_id)
    return np.asarray(out, dtype=np.int32)


def convert_file(src_npy: str, dst_npy: str, gpt2_dir: str, qwen3_dir: str, seq_len: int, workers: int, chunk_rows: int = 1024):
    if os.path.exists(dst_npy):
        arr = np.load(dst_npy, mmap_mode="r")
        print(f"[SKIP] {dst_npy} already exists: shape={arr.shape} dtype={arr.dtype}", flush=True)
        return
    t0 = time.time()
    src = np.load(src_npy, mmap_mode="r")
    n_rows = src.shape[0] if src.ndim == 2 else (src.size // seq_len)
    src2d = src.reshape(-1, seq_len)[:n_rows]
    print(f"[RETOK] {src_npy} -> {dst_npy} | src_rows={n_rows} workers={workers}", flush=True)

    chunks = [np.asarray(src2d[i : i + chunk_rows], dtype=np.uint16) for i in range(0, n_rows, chunk_rows)]
    parts = []
    done_rows = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(gpt2_dir, qwen3_dir)) as ex:
        for res in ex.map(_convert_chunk, chunks):
            parts.append(res)
            done_rows += chunk_rows
            if len(parts) % 50 == 0:
                print(f"  progress: {min(done_rows, n_rows)}/{n_rows} rows ({time.time() - t0:.1f}s)", flush=True)

    flat = np.concatenate(parts, axis=0)
    n_seq = flat.size // seq_len
    arr2d = flat[: n_seq * seq_len].reshape(n_seq, seq_len)
    os.makedirs(os.path.dirname(os.path.abspath(dst_npy)), exist_ok=True)
    np.save(dst_npy, arr2d)
    print(
        f"[DONE] {dst_npy}: shape={arr2d.shape} dtype={arr2d.dtype} "
        f"max_id={int(arr2d.max())} tokens={arr2d.size/1e6:.2f}M wall={time.time()-t0:.1f}s",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpt2-dir", default="data/lm/gpt2")
    ap.add_argument("--qwen3-dir", default="/mnt/shared-storage-user/marti/liukaifeng/model/Qwen3-0.6B")
    ap.add_argument("--src-train", required=True)
    ap.add_argument("--src-val", required=True)
    ap.add_argument("--dst-train", required=True)
    ap.add_argument("--dst-val", required=True)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    convert_file(args.src_val, args.dst_val, args.gpt2_dir, args.qwen3_dir, args.seq_len, min(args.workers, 16), chunk_rows=512)
    convert_file(args.src_train, args.dst_train, args.gpt2_dir, args.qwen3_dir, args.seq_len, args.workers, chunk_rows=1024)


if __name__ == "__main__":
    main()
