#!/usr/bin/env python3
"""Dry run only: a RANDOM LoRA-shaped .safetensors (Wan2.1-1.3B layout: 30 blocks, width 1536, FFN 8960, rank 16),
float16, with a fake metadata header so the stripping step has something to remove. No real weights, no project data.
Writes the safetensors format directly (8-byte header length, JSON header, raw little-endian data): numpy only.
Usage: make_dummy_lora.py OUT.safetensors"""
import json, struct, sys
import numpy as np

rng = np.random.default_rng(0); r, d, ff = 16, 1536, 8960; T = {}
for b in range(30):
    for m in ["self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o"]:
        T[f"blocks.{b}.{m}.lora_A.weight"] = (rng.standard_normal((r, d)) * 0.01).astype("<f2")
        T[f"blocks.{b}.{m}.lora_B.weight"] = (rng.standard_normal((d, r)) * 0.01).astype("<f2")
    for m, (i, o) in {"ffn.0": (d, ff), "ffn.2": (ff, d)}.items():
        T[f"blocks.{b}.{m}.lora_A.weight"] = (rng.standard_normal((r, i)) * 0.01).astype("<f2")
        T[f"blocks.{b}.{m}.lora_B.weight"] = (rng.standard_normal((o, r)) * 0.01).astype("<f2")
hdr, off = {"__metadata__": {"dummy_run_name": "dry-run-not-real", "dummy_caption": "random numbers"}}, 0
for k, v in T.items():
    hdr[k] = {"dtype": "F16", "shape": list(v.shape), "data_offsets": [off, off + v.nbytes]}; off += v.nbytes
h = json.dumps(hdr, separators=(",", ":")).encode(); h += b" " * (-len(h) % 8)
with open(sys.argv[1], "wb") as f:
    f.write(struct.pack("<Q", len(h))); f.write(h)
    for v in T.values(): f.write(v.tobytes())
print(sys.argv[1], sum(v.size for v in T.values()), "random numbers")
