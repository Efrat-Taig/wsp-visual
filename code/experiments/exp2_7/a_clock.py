#!/usr/bin/env python3
"""The "A clock" (the PI, 2026-11-19; definition written before computing). Free check, no Astra call.

All LoRAs start from the SAME random A (seed 42), drawn uniformly from [-b, b], b = 1/sqrt(1536). The exact start is
not in the files, but its expected energy is known: per layer 16 x 1536 x b^2 / 3 = 16/3, i.e. 1280 over 240 layers.
  M  = sum over layers of ||A||_F^2 - 1280   (A's energy above the starting energy: grows as A moves)
  out = share of A entries outside [-b, b]  (only movement can put an entry there)
Rule (same form as the size baseline): Longer = the adapter with the larger M; "same" if |ln(M_X / M_Y)| < 0.05.
Compared, for every pair of the experiments, with the size baseline (total update ||BA||) and the truth.
Usage: a_clock.py   (reads <outputs>/astra/loras/<name>/pytorch_lora_weights.safetensors)
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import lora_io

R = os.path.expanduser("<outputs>/astra/loras"); b = 1 / np.sqrt(1536)
NAMES = ["pupA_r16_s1000", "pupA_r16_s1500", "pupA_r16_s3000", "pupA_r16_s5000", "pupB_r16_s3000", "pupB_r16_s5000"]
S = {}
for n in NAMES:
    E = 0.0; tot = 0; out = 0; size2 = 0.0
    for _, A, B in lora_io.pairs(lora_io.read(f"{R}/{n}/pytorch_lora_weights.safetensors")[0]):
        A = A.astype(np.float64); E += float((A ** 2).sum()); tot += A.size; out += int((np.abs(A) > b).sum())
        size2 += float((lora_io.svals(A, B) ** 2).sum())
    S[n] = {"M": E - 240 * 16 / 3, "out": out / tot, "size": np.sqrt(size2)}
short = lambda n: n.replace("_r16_s", " ")
print(f"{'adapter':12s} {'steps':>6s} {'A clock M':>10s} {'A outside':>10s} {'size |BA|':>10s}")
for n in NAMES: print(f"{short(n):12s} {n.split('_s')[1]:>6s} {S[n]['M']:10.1f} {100 * S[n]['out']:9.2f}% {S[n]['size']:10.2f}")
def verdict(x, y):
    return "same" if abs(np.log(x / y)) < 0.05 else ("first" if x > y else "second")
PAIRS = [("Exp 3", "pupA_r16_s1500", "pupA_r16_s3000"), ("Exp 5", "pupA_r16_s3000", "pupA_r16_s5000"), ("Exp 6", "pupA_r16_s1000", "pupA_r16_s5000"),
         ("Exp 4", "pupA_r16_s3000", "pupB_r16_s3000"), ("Exp 7a", "pupA_r16_s3000", "pupB_r16_s5000"), ("Exp 7b", "pupA_r16_s5000", "pupB_r16_s3000"),
         ("(extra)", "pupA_r16_s5000", "pupB_r16_s5000"), ("(extra)", "pupA_r16_s1000", "pupB_r16_s3000"), ("(extra)", "pupA_r16_s1500", "pupB_r16_s3000")]
print(f"\n{'pair':8s} {'first vs second':32s} {'truth':>7s} {'A clock':>8s} {'M ratio':>8s} {'size':>7s} {'size ratio':>10s}")
for lab, p, q in PAIRS:
    sp, sq = int(p.split("_s")[1]), int(q.split("_s")[1]); t = "same" if sp == sq else ("first" if sp > sq else "second")
    a, s = verdict(S[p]["M"], S[q]["M"]), verdict(S[p]["size"], S[q]["size"])
    mark = lambda v: v + (" ok" if v == t else " WRONG")
    print(f"{lab:8s} {short(p) + ' vs ' + short(q):32s} {t:>7s} {mark(a):>11s} {S[p]['M'] / S[q]['M']:8.3f} {mark(s):>11s} {S[p]['size'] / S[q]['size']:10.3f}")
