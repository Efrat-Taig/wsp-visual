#!/usr/bin/env python3
"""Experiment 1 noise-LoRA candidates (correct answer: "nothing was learned"). Same file layout, names, shapes and rank
as the real pupA rank-16 LoRA; no training, no GPU. Seed fixed. Written without metadata.
  shuffle  : every A and every B of the real pupA r16 step-3000 LoRA with its entries randomly permuted (keeps each
             matrix's exact values and norm, so it keeps the real per-layer norm profile; destroys all directions)
  layer    : A drawn from the PEFT initial distribution U(-1/sqrt(1536), 1/sqrt(1536)); B ~ Normal(0, s_layer) with
             s_layer = std of the real B in that layer (keeps the real per-layer norm profile)
  global   : A as in `layer`; B ~ Normal(0, s) with ONE scale s for all layers, chosen so the total ||B@A|| equals the
             real LoRA's (no per-layer profile: nothing about the real training survives)
Usage: make_noise_lora.py --real REAL.safetensors --kind shuffle|layer|global --out OUT.safetensors [--seed 0]
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import lora_io

ap = argparse.ArgumentParser(); ap.add_argument("--real", required=True); ap.add_argument("--kind", choices=["shuffle", "layer", "global"], required=True)
ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
real, _ = lora_io.read(a.real); rng = np.random.default_rng(a.seed); out = {}
bound = 1 / np.sqrt(1536)
for name, A, B in lora_io.pairs(real):
    if a.kind == "shuffle":
        nA = rng.permutation(A.ravel()).reshape(A.shape); nB = rng.permutation(B.ravel()).reshape(B.shape)
    else:
        nA = rng.uniform(-bound, bound, A.shape).astype(np.float32)
        nB = rng.standard_normal(B.shape).astype(np.float32) * (B.std() if a.kind == "layer" else 1.0)
    out[name + ".lora_A.weight"], out[name + ".lora_B.weight"] = nA, nB
if a.kind == "global":   # one scale for every B so that the total ||B@A|| matches the real LoRA's
    tot = lambda t: np.sqrt(sum((lora_io.svals(A, B) ** 2).sum() for _, A, B in lora_io.pairs(t)))
    k = tot(real) / tot(out)
    for n in out:
        if n.endswith("lora_B.weight"): out[n] = out[n] * np.float32(k)
assert set(out) == set(real) and all(out[n].shape == real[n].shape for n in out)
lora_io.write(a.out, out)
print("wrote", a.out, a.kind, "seed", a.seed)
