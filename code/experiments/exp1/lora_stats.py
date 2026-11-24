#!/usr/bin/env python3
"""Per-layer statistics of LoRA files (real and noise), for the Experiment 1 design. No forward pass: weights only.

Per LoRA pair (A: r x 1536, B: 1536 x r; update = B @ A):
  ||A||_F, ||B||_F, ||B@A||_F, singular values of B@A (factored, see lora_io.svals), top-1 share s1^2 / sum s^2,
  stable rank sum s^2 / s1^2, and std(A) vs the PEFT initial distribution of A (kaiming-uniform a=sqrt(5):
  U(-1/sqrt(1536), +1/sqrt(1536)), std 0.01473).
Usage: lora_stats.py --lora NAME=PATH [--lora ...] --out-dir DIR
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import lora_io

INIT_STD = (1 / np.sqrt(1536)) / np.sqrt(3)


def stats(path):
    t, _ = lora_io.read(path); rows = []
    for name, A, B in lora_io.pairs(t):
        s = lora_io.svals(A, B); e = s ** 2
        rows.append({"layer": name.replace("transformer.blocks.", "b").replace(".to_out.0", ".to_out"),
                     "normA": float(np.linalg.norm(A)), "normB": float(np.linalg.norm(B)), "normBA": float(np.sqrt(e.sum())),
                     "top1_share": float(e[0] / e.sum()), "stable_rank": float(e.sum() / e[0]), "stdA_over_init": float(A.std() / INIT_STD),
                     "sv": [float(x) for x in s]})
    return rows


def summary(rows):
    g = lambda k: np.array([r[k] for r in rows])
    nba = g("normBA"); sv = np.array([np.array(r["sv"]) / np.sqrt((np.array(r["sv"]) ** 2).sum()) for r in rows])
    by = lambda pre: float(np.mean([r["normBA"] for r in rows if pre in r["layer"]]))
    return {"layers": len(rows), "rank": len(rows[0]["sv"]), "total_normBA": float(np.sqrt((nba ** 2).sum())),
            "normBA_median": float(np.median(nba)), "normBA_max_over_median": float(nba.max() / np.median(nba)),
            "normBA_cv": float(nba.std() / nba.mean()), "self_attn_mean": by("attn1"), "cross_attn_mean": by("attn2"),
            "top1_share_median": float(np.median(g("top1_share"))), "stable_rank_median": float(np.median(g("stable_rank"))),
            "stdA_over_init_median": float(np.median(g("stdA_over_init"))), "normB_median": float(np.median(g("normB"))),
            "mean_normalised_spectrum": [float(x) for x in sv.mean(0)]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--lora", action="append", required=True); ap.add_argument("--out-dir", required=True); a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True); allres = {}
    for spec in a.lora:
        name, path = spec.split("=", 1); rows = stats(path); allres[name] = {"summary": summary(rows), "per_layer": rows}
        s = allres[name]["summary"]
        print(f"{name:22s} total |BA| {s['total_normBA']:8.3f}  median |BA| {s['normBA_median']:.4f}  max/median {s['normBA_max_over_median']:5.2f}  "
              f"CV {s['normBA_cv']:.2f}  self/cross {s['self_attn_mean']:.4f}/{s['cross_attn_mean']:.4f}  top1 {s['top1_share_median']:.3f}  "
              f"stable rank {s['stable_rank_median']:.2f}  std(A)/init {s['stdA_over_init_median']:.3f}  |B| {s['normB_median']:.4f}")
    with open(os.path.join(a.out_dir, "lora_stats.json"), "w") as fh: json.dump(allres, fh)
    print("saved", a.out_dir)
