#!/usr/bin/env python3
"""Write a network's weights as text in exactly the format Takehi et al. showed Astra (3 decimals, one line per row).

Reverse-engineered from their `networks/<id>_weights.txt`; `--verify` rebuilds their three files from their `.npz`
and must report IDENTICAL for all three before this writer is used on our own network.
Usage:
  python format_weights.py --verify
  python format_weights.py --npz NET.npz --out NET_weights.txt
"""
import argparse, hashlib, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def num(v):
    s = f"{v:.3f}"
    return "0.000" if s == "-0.000" else s          # their files contain no "-0.000"


def rows(m):
    return "\n".join(" ".join(num(v) for v in r) for r in np.atleast_2d(m))


def to_text(z):
    W1, b1, W2, b2, W3, b3 = (np.asarray(z[k], dtype=np.float64) for k in ("W1", "b1", "W2", "b2", "W3", "b3"))
    H = W1.shape[1]
    assert W1.shape == (160, H) and W2.shape == (H, H) and W3.shape == (H, 144) and b1.shape == (H,) and b2.shape == (H,) and b3.shape == (144,)
    parts = [
        f"The network's weights (H = {H}). Values rounded to 3 decimals.", "",
        f"W1 (layer 1 weights), shape 160 x {H}: one line per row (row i = input i: rows 0..143 are pixels, rows 144..159 the step encoding)", rows(W1), "",
        f"b1 (layer 1 biases), shape {H}:", rows(b1), "",
        f"W2 (layer 2 weights), shape {H} x {H}: one line per row", rows(W2), "",
        f"b2 (layer 2 biases), shape {H}:", rows(b2), "",
        f"W3 (output layer weights), shape {H} x 144: one line per row (row i = unit i of h2; column j = pixel j)", rows(W3), "",
        f"b3 (output layer biases), shape 144:", rows(b3),
    ]
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--verify", action="store_true"); ap.add_argument("--npz"); ap.add_argument("--out"); a = ap.parse_args()
    if a.verify:
        bad = 0
        for mid in ("246a5b58", "a6a9dfb7", "d88aba69"):
            mine = to_text(np.load(os.path.join(HERE, "source", "networks", f"{mid}.npz"), allow_pickle=False))
            theirs = open(os.path.join(HERE, "source", "networks", f"{mid}_weights.txt"), encoding="utf-8", newline="").read()
            same = mine == theirs; bad += not same
            print(f"{mid}: {'IDENTICAL' if same else 'DIFFERENT'} ({len(mine):,} vs {len(theirs):,} chars)")
        sys.exit(1 if bad else 0)
    if a.npz and a.out:
        t = to_text(np.load(a.npz, allow_pickle=False))
        with open(a.out, "w", encoding="utf-8", newline="") as fh: fh.write(t)
        print(f"wrote {a.out}: {len(t):,} chars, sha256 {hashlib.sha256(t.encode()).hexdigest()}")
    else:
        ap.print_help()
