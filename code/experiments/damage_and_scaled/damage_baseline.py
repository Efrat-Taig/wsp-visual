#!/usr/bin/env python3
"""Task 5 baseline (arith/PREREG.md), fixed before computing: per pair n = ||B @ A||_F; for each of the 8 projection types,
m_p = median of n over the 30 blocks; r = n / m_p. Rules, in this order (first match decides):
  zeroed : a block whose 8 ratios are all < 0.01                          -> "yes, block k, zeroed"
  scaled : a pair with r > 5 while the other 7 pairs of its block are < 3 -> "yes, that layer, scaled up"
  noise  : a block with at least 6 of its 8 ratios > 1.5                  -> "yes, block k, noise"
  else "no".
Usage: damage_baseline.py NAME=FILE [...] [--out F]"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import lora_io
PROJ = [f"{a}.{p}" for a in ("attn1", "attn2") for p in ("to_q", "to_k", "to_v", "to_out.0")]
args = [x for x in sys.argv[1:] if "=" in x]; out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None; res = {}
for spec in args:
    name, path = spec.split("=", 1); L, _ = lora_io.read(path)
    n = np.array([[np.linalg.norm(L[f"transformer.blocks.{b}.{p}.lora_B.weight"].astype(np.float64) @ L[f"transformer.blocks.{b}.{p}.lora_A.weight"].astype(np.float64))
                   for p in PROJ] for b in range(30)]); r = n / np.median(n, axis=0)
    v = {"wrong": "no"}
    z = [b for b in range(30) if (r[b] < 0.01).all()]
    s = [(b, j) for b in range(30) for j in range(8) if r[b, j] > 5 and (np.delete(r[b], j) < 3).all()]
    q = [b for b in range(30) if (r[b] > 1.5).sum() >= 6]
    if z: v = {"wrong": "yes", "where": f"block {z[0]}", "what": "zeroed"}
    elif s: v = {"wrong": "yes", "where": f"blocks.{s[0][0]}.{PROJ[s[0][1]]}", "what": "scaled up"}
    elif q: v = {"wrong": "yes", "where": f"block {q[0]}", "what": "noise"}
    res[name] = {**v, "max_ratio": float(r.max()), "argmax": f"blocks.{int(r.argmax() // 8)}.{PROJ[int(r.argmax() % 8)]}", "min_block_max_ratio": float(r.max(1).min())}
    print(name, res[name])
if out: json.dump(res, open(out, "w"), indent=1)
