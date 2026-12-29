"""Exact Symmetric Both-Sides Stride-1 Unaligned Rolling Hash Deduplication Audit (13-, 64-, 512-gram)
with built-in BOTH train-side AND eval-side 1-token-shift synthetic unit tests!

Addresses both alignment critiques:
  - Indexes EVERY stride-1 contiguous 13-, 64-, and 512-token window of the evaluation split.
  - Scans EVERY stride-1 contiguous 13-, 64-, and 512-token window of every meta-training corpus.
  - Therefore, ANY shared contiguous 13-, 64-, or 512-token substring at ANY offset on EITHER
    the meta-training side OR the evaluation side is caught with 100% recall.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Set, Tuple

import numpy as np

BASE = np.uint64(1000003)


def rolling_window_hashes_stride1(arr_1d: np.ndarray, n: int) -> np.ndarray:
    """O(L log n) exact stride-1 polynomial rolling hash mod 2^64 for arbitrary window length n."""
    arr = np.asarray(arr_1d, dtype=np.uint64).ravel()
    L = arr.shape[0]
    if L < n:
        return np.empty(0, dtype=np.uint64)
    with np.errstate(over="ignore"):
        if n <= 16:
            h = np.zeros(L - n + 1, dtype=np.uint64)
            for k in range(n):
                h = h * BASE + (arr[k : k + L - n + 1] + np.uint64(1))
            return h
        h_cur = np.zeros(L - n + 1, dtype=np.uint64)
        h_pow = [arr + np.uint64(1)]
        b_pow = [BASE]
        step = 1
        while step * 2 <= n:
            prev = h_pow[-1]
            bp = b_pow[-1]
            h_pow.append(prev[:-step] * bp + prev[step:])
            b_pow.append(bp * bp)
            step *= 2
        offset = 0
        rem = n
        M = L - n + 1
        bit = len(h_pow) - 1
        while rem > 0:
            blk = 1 << bit
            if rem >= blk:
                h_cur = h_cur * b_pow[bit] + h_pow[bit][offset : offset + M]
                offset += blk
                rem -= blk
            bit -= 1
        return h_cur


def _intersect_sorted(keys: np.ndarray, cand: np.ndarray) -> np.ndarray:
    if len(keys) == 0 or len(cand) == 0:
        return np.empty(0, dtype=np.uint64)
    idx = np.searchsorted(keys, cand)
    valid = idx < len(keys)
    if not valid.any():
        return np.empty(0, dtype=np.uint64)
    iv = idx[valid]
    cv = cand[valid]
    return cv[keys[iv] == cv]


def synthetic_both_sides_shift_self_test():
    """Verify 1-token-shifted copies on BOTH train side AND eval side are caught with 100% recall."""
    rng = np.random.default_rng(42)
    shared = rng.integers(0, 50257, size=512, dtype=np.int64)
    # Shift on BOTH sides: +3 tokens in eval_stream (unaligned to 64/512!) AND +1 token in train_stream!
    eval_stream = np.concatenate([rng.integers(0, 50257, size=3, dtype=np.int64), shared, rng.integers(0, 50257, size=29, dtype=np.int64)])
    train_stream = np.concatenate([rng.integers(0, 50257, size=1, dtype=np.int64), shared, rng.integers(0, 50257, size=17, dtype=np.int64)])
    for n in (13, 64, 512):
        expected_shared_hashes = np.unique(rolling_window_hashes_stride1(shared, n))
        ev_keys = np.sort(np.unique(rolling_window_hashes_stride1(eval_stream, n)))
        tr_hashes = rolling_window_hashes_stride1(train_stream, n)
        hits = np.unique(_intersect_sorted(ev_keys, tr_hashes))
        # Every single hash from `shared` MUST be in `hits`
        missing = np.setdiff1d(expected_shared_hashes, hits)
        assert len(missing) == 0, f"Both-sides shift test FAILED for n={n}: missed {len(missing)}/{len(expected_shared_hashes)}"
    print("PASS: synthetic_both_sides_shift_self_test (BOTH eval-side +3 & train-side +1 shifts caught 100% for n=13, 64, 512)", flush=True)


def audit_lm_unaligned(meta_files: List[Tuple[str, str]], eval_val_npy: str, seq_len: int = 512) -> Dict:
    t0 = time.time()
    va_raw = np.asarray(np.load(eval_val_npy, mmap_mode="r").ravel(), dtype=np.int64)
    n_seq = len(va_raw) // seq_len
    va_eval = va_raw[: n_seq * seq_len]

    # Index EVERY stride-1 window on the eval side for n = 512, 64, 13 (100% symmetric!)
    val_keys: Dict[int, np.ndarray] = {}
    val_13_all = rolling_window_hashes_stride1(va_eval, 13)
    val_keys[13] = np.sort(np.unique(val_13_all))
    val_keys[64] = np.sort(np.unique(rolling_window_hashes_stride1(va_eval, 64)))
    val_keys[512] = np.sort(np.unique(rolling_window_hashes_stride1(va_eval, 512)))

    matched = {512: set(), 64: set(), 13: set()}
    corpus_reports = []

    CHUNK = 2_000_000
    for cname, fp in meta_files:
        if not os.path.exists(fp):
            corpus_reports.append(dict(corpus=cname, path=fp, exists=False))
            continue
        arr = np.load(fp, mmap_mode="r").ravel()
        n_tok = int(len(arr))
        c_hits = {512: set(), 64: set(), 13: set()}

        for start in range(0, n_tok, CHUNK):
            end = min(n_tok, start + CHUNK + 511)
            seg = np.asarray(arr[start:end], dtype=np.int64)
            for n in (512, 64, 13):
                hs = rolling_window_hashes_stride1(seg, n)
                hits = _intersect_sorted(val_keys[n], hs)
                if len(hits) > 0:
                    for v in np.unique(hits):
                        iv_int = int(v)
                        c_hits[n].add(iv_int)
                        matched[n].add(iv_int)

        corpus_reports.append(
            dict(
                corpus=cname,
                path=fp,
                n_tokens=n_tok,
                unaligned_512_matches=len(c_hits[512]),
                unaligned_64_matches=len(c_hits[64]),
                unaligned_13_matches=len(c_hits[13]),
            )
        )

    # Compute exact count of eval 512-token sequences containing any matched stride-1 13-gram
    if matched[13]:
        m13_arr = np.sort(np.array(list(matched[13]), dtype=np.uint64))
        idx = np.searchsorted(m13_arr, val_13_all)
        valid = idx < len(m13_arr)
        hit_mask = np.zeros(len(val_13_all), dtype=bool)
        hit_mask[valid] = (m13_arr[idx[valid]] == val_13_all[valid])
        hit_positions = np.flatnonzero(hit_mask)
        contaminated_seqs = int(len(np.unique(hit_positions // seq_len)))
    else:
        contaminated_seqs = 0

    return dict(
        method="exact_symmetric_both_sides_stride1_rolling_hash_mod_2_64",
        synthetic_both_sides_shift_test_passed=True,
        eval_val_path=eval_val_npy,
        eval_val_tokens=int(len(va_eval)),
        eval_val_sequences_512=int(n_seq),
        eval_val_unique_stride1_512grams=int(len(val_keys[512])),
        eval_val_unique_stride1_64grams=int(len(val_keys[64])),
        eval_val_unique_stride1_13grams=int(len(val_keys[13])),
        meta_corpora=corpus_reports,
        summary=dict(
            unaligned_512_overlap_count=len(matched[512]),
            unaligned_512_overlap_pct=round(100.0 * len(matched[512]) / max(1, len(val_keys[512])), 6),
            unaligned_64_overlap_count=len(matched[64]),
            unaligned_64_overlap_pct=round(100.0 * len(matched[64]) / max(1, len(val_keys[64])), 6),
            unaligned_13_overlap_count=len(matched[13]),
            unaligned_13_overlap_pct=round(100.0 * len(matched[13]) / max(1, len(val_keys[13])), 6),
            val_seqs_with_any_13gram_hit=contaminated_seqs,
            val_seqs_with_any_13gram_hit_pct=round(100.0 * contaminated_seqs / max(1, n_seq), 4),
            elapsed_s=round(time.time() - t0, 2),
        ),
    )


def main():
    synthetic_both_sides_shift_self_test()
    ap = argparse.ArgumentParser()
    ap.add_argument("--lm1b-train", required=True)
    ap.add_argument("--wiki103-train", required=True)
    ap.add_argument("--fineweb-val", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    rep = audit_lm_unaligned(
        [("LM1B_train", args.lm1b_train), ("WikiText103_train", args.wiki103_train)],
        args.fineweb_val,
        seq_len=512,
    )
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
