#!/usr/bin/env python3
"""Check of Astra's Exp 2 claim (exp2-r01): "blocks 20-29 contribute 48.81 % of update energy, 26-29 contribute 30.09 %;
largest single update block 26 cross-attention to_v, norm 1.682". Energy = squared Frobenius norm of B @ A per layer.
Also compared with what an even spread would give (10/30 = 33.3 %, 4/30 = 13.3 %), and for the other pupA/pupB LoRAs.
Usage: check_block_claim.py NAME=PATH [...]"""
import os, re, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import lora_io
for spec in sys.argv[1:]:
    name, path = spec.split("=", 1); e = {}; top = (0, "")
    for n, A, B in lora_io.pairs(lora_io.read(path)[0]):
        s2 = float((lora_io.svals(A, B) ** 2).sum()); b = int(re.search(r"blocks\.(\d+)\.", n).group(1)); e[b] = e.get(b, 0) + s2
        if s2 > top[0]: top = (s2, n)
    tot = sum(e.values()); f = lambda lo, hi: 100 * sum(e[b] for b in range(lo, hi + 1)) / tot
    order = sorted(e, key=e.get, reverse=True)[:3]
    print(f"{name:16s} blocks 0-9 {f(0,9):5.2f} %  10-19 {f(10,19):5.2f} %  20-29 {f(20,29):5.2f} %  26-29 {f(26,29):5.2f} %  "
          f"top blocks {order}  largest layer {top[1].replace('transformer.', '')} norm {np.sqrt(top[0]):.3f}")
