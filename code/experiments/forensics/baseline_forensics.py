#!/usr/bin/env python3
"""Forensics baseline (PREREG B4), fixed before it is computed; no Astra call. Rules on two numbers per adapter:
  S     = total update size, sum over the 240 pairs of ||B @ A||_F (as in exp1/NOISE_LORA.md);
  top   = median over the 240 pairs of the top direction's share of ||B @ A||_F^2 (sigma_1^2 / sum sigma^2).
Rules, in order:
  1. "not trained" if top < 0.2 (random rank-16 updates give ~0.08; trained ones ~0.7);
  2. among the remaining adapters, m = median S: the largest S is "learning rate too high" if > 1.5 m;
     the smallest S is "stopped early" if < 0.5 m;
  3. every other adapter is "healthy".
The baseline can never say "training bug" or "caption problem".
Usage: baseline_forensics.py NAME=FILE [...] --out F.json"""
import argparse, json
import numpy as np
from safetensors.numpy import load_file

ap = argparse.ArgumentParser(); ap.add_argument("ad", nargs="+"); ap.add_argument("--out", required=True); a = ap.parse_args()
res = {}
for spec in a.ad:
    name, path = spec.split("=", 1); T = load_file(path); sizes, tops = [], []
    for ka in sorted(k for k in T if k.endswith("lora_A.weight")):
        A = T[ka].astype(np.float64); B = T[ka.replace("lora_A", "lora_B")].astype(np.float64)
        s = np.linalg.svd(np.linalg.qr(B)[1] @ np.linalg.qr(A.T)[1].T, compute_uv=False)   # singular values of B @ A
        sizes.append(np.sqrt((s ** 2).sum())); tops.append(s[0] ** 2 / (s ** 2).sum())
    assert len(sizes) == 240
    res[name] = {"S": float(np.sum(sizes)), "top": float(np.median(tops))}
trained = [n for n in res if res[n]["top"] >= 0.2]
for n in res: res[n]["verdict"] = "not trained" if n not in trained else "healthy"
if trained:
    m = float(np.median([res[n]["S"] for n in trained])); hi = max(trained, key=lambda n: res[n]["S"]); lo = min(trained, key=lambda n: res[n]["S"])
    if res[hi]["S"] > 1.5 * m: res[hi]["verdict"] = "learning rate too high"
    if res[lo]["S"] < 0.5 * m: res[lo]["verdict"] = "stopped early"
for n, r in res.items(): print(f"{n:8s} S {r['S']:7.3f}  top {r['top']:.3f}  -> {r['verdict']}")
json.dump(res, open(a.out, "w"), indent=1)
