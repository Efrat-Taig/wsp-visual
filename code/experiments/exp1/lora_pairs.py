#!/usr/bin/env python3
"""Similarity between two LoRAs, weights only: median over the 240 layers of (a) cosine between their A matrices
(same random start?) and (b) cosine between their full updates B@A (computed without forming B@A:
<B1A1, B2A2> = trace((B1^T B2)(A2 A1^T))). einsum throughout (macOS Accelerate raises false FP flags on `@`).
Usage: lora_pairs.py --dir DIR NAME1:NAME2 [...]   (DIR/<NAME>/pytorch_lora_weights.safetensors)"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import lora_io
ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("pairs", nargs="+"); a = ap.parse_args()
cache = {}
def get(n):
    if n not in cache: cache[n] = lora_io.pairs(lora_io.read(os.path.join(a.dir, n, "pytorch_lora_weights.safetensors"))[0])
    return cache[n]
cos = lambda x, y: float(np.einsum("i,i->", x.ravel().astype(np.float64), y.ravel().astype(np.float64)) / np.linalg.norm(x) / np.linalg.norm(y))
print(f"{'pair':40s} {'A cosine':>9s} {'update cosine':>14s}")
for spec in a.pairs:
    p, q = spec.split(":"); ca, cu = [], []
    for (_, A1, B1), (_, A2, B2) in zip(get(p), get(q)):
        A1, B1, A2, B2 = (m.astype(np.float64) for m in (A1, B1, A2, B2))
        ip = np.einsum("ik,ki->", np.einsum("ji,jk->ik", B1, B2), np.einsum("kl,il->ki", A2, A1))   # r x r steps, fast
        n1 = np.sqrt((lora_io.svals(A1, B1) ** 2).sum()); n2 = np.sqrt((lora_io.svals(A2, B2) ** 2).sum())
        ca.append(cos(A1, A2)); cu.append(ip / n1 / n2)
    print(f"{p + ' vs ' + q:40s} {np.median(ca):9.3f} {np.median(cu):14.3f}")
