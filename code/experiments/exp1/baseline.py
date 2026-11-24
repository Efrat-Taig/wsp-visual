#!/usr/bin/env python3
"""Non-LLM baseline for "did this LoRA learn anything?" (Experiment 1 PREREG section 4b, fixed 2026-11-19).

Per LoRA layer: top-direction share of the update B @ A = s1^2 / sum(s_i^2) (singular values, factored: lora_io.svals).
Rule: Learned = yes if the MEDIAN share over layers >= 0.25, else no. All-zero updates -> no. Rank < 4 -> undefined
(at rank 1 the share is 1 by construction). Weights only; no model, no tuning per run.
Usage: baseline.py NAME=PATH [NAME=PATH ...] [--out baseline.json]
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import lora_io

THRESHOLD, MIN_RANK = 0.25, 4


def verdict(path):
    t, _ = lora_io.read(path); shares, rank, zero = [], None, 0
    for _, A, B in lora_io.pairs(t):
        rank = A.shape[0]; e = lora_io.svals(A, B) ** 2
        if e.sum() == 0: zero += 1; continue
        shares.append(float(e[0] / e.sum()))
    med = float(np.median(shares)) if shares else 0.0
    if not shares: v = "no"
    elif rank < MIN_RANK: v = "undefined"
    else: v = "yes" if med >= THRESHOLD else "no"
    return {"learned": v, "median_top_share": med, "rank": rank, "layers": len(shares) + zero, "zero_layers": zero}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("lora", nargs="+"); ap.add_argument("--out"); a = ap.parse_args()
    res = {}
    for spec in a.lora:
        name, path = spec.split("=", 1); r = res[name] = verdict(path)
        print(f"{name:22s} rank {r['rank']:2d}  median top-direction share {r['median_top_share']:.3f}  "
              f"(threshold {THRESHOLD})  ->  Learned: {r['learned']}")
    if a.out: json.dump({"threshold": THRESHOLD, "min_rank": MIN_RANK, "results": res}, open(a.out, "w"), indent=1)
