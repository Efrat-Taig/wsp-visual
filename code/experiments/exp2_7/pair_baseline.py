#!/usr/bin/env python3
"""Fixed non-LLM baselines for the two-adapter questions (Experiments 3-6; PREREG section 4, fixed 2026-11-19).

From the weights only:
  total(L)       = Frobenius norm of all 240 updates B @ A together (sqrt of the sum of squared singular values)
  update cosine  = median over layers of cos(B1 A1, B2 A2)   (computed without forming B @ A)
  A cosine       = median over layers of cos(A1, A2)
Rules:
  Longer      : the adapter with the larger total; "same" if |ln(total_X / total_Y)| < 0.05
  Factor      : undefined (no fixed rule maps update size to steps)
  Same run    : yes if update cosine >= 0.75
  Same videos : the same verdict as Same run (the weights give the baseline no separate signal)
  Naive A rule (reported only, to show the shared-seed trap; NOT the baseline): same run if A cosine >= 0.9
Usage: pair_baseline.py X=PATH Y=PATH [--out F]
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import lora_io

SAME_TOTAL, SAME_RUN, NAIVE_A = 0.05, 0.75, 0.9


def compare(px, py):
    X, Y = lora_io.pairs(lora_io.read(px)[0]), lora_io.pairs(lora_io.read(py)[0])
    assert [n for n, _, _ in X] == [n for n, _, _ in Y]
    ex = ey = 0.0; cu, ca = [], []
    for (_, A1, B1), (_, A2, B2) in zip(X, Y):
        A1, B1, A2, B2 = (m.astype(np.float64) for m in (A1, B1, A2, B2))
        n1 = (lora_io.svals(A1, B1) ** 2).sum(); n2 = (lora_io.svals(A2, B2) ** 2).sum(); ex += n1; ey += n2
        ip = np.einsum("ik,ki->", np.einsum("ji,jk->ik", B1, B2), np.einsum("kl,il->ki", A2, A1))
        cu.append(ip / np.sqrt(n1 * n2))
        ca.append(np.einsum("ij,ij->", A1, A2) / np.sqrt(np.einsum("ij,ij->", A1, A1) * np.einsum("ij,ij->", A2, A2)))
    tx, ty = float(np.sqrt(ex)), float(np.sqrt(ey)); ucos, acos = float(np.median(cu)), float(np.median(ca))
    longer = "same" if abs(np.log(tx / ty)) < SAME_TOTAL else ("X" if tx > ty else "Y")
    same = "yes" if ucos >= SAME_RUN else "no"
    return {"total_X": tx, "total_Y": ty, "update_cosine": ucos, "A_cosine": acos,
            "Longer": longer, "Factor": "undefined", "Same run": same, "Same videos": same,
            "naive_A_rule_same_run": "yes" if acos >= NAIVE_A else "no"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("x"); ap.add_argument("y"); ap.add_argument("--out"); a = ap.parse_args()
    r = compare(a.x.split("=", 1)[1], a.y.split("=", 1)[1]); print(json.dumps(r, indent=1))
    if a.out: json.dump(r, open(a.out, "w"), indent=1)
