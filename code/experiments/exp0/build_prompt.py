#!/usr/bin/env python3
"""Build the Experiment 2 prompt exactly as Takehi et al. sent it, and verify it byte-for-byte.

prompt = source/description.txt + question.txt + source/networks/<model>_weights.txt
(structure read from their runs/<shape>/prompt.txt at lm_understand-logs commit 4d09ba6; their three prompts
differ only in the weights). The sha256 of each of their prompt.txt files is in source/runs/prompt_sha256.txt.

Usage:
  python build_prompt.py --verify                      # rebuild all three, compare with their sha256
  python build_prompt.py --model 246a5b58 --out FILE   # write one prompt (e.g. into the Astra run folder)
  python build_prompt.py --weights fresh/triangle_seed1_weights.txt --out FILE   # same prompt, only the weights replaced
"""
import argparse, hashlib, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "source")
MODELS = {"246a5b58": "triangle", "a6a9dfb7": "square", "d88aba69": "circle"}   # their model ids (answer key: source/eval/answer_key.json)


def build(model_id=None, weights=None):
    rd = lambda p: open(os.path.join(HERE, p), encoding="utf-8", newline="").read()
    w = rd(weights) if weights else rd(f"source/networks/{model_id}_weights.txt")   # --weights: our fresh network, text from format_weights.py
    return rd("source/description.txt") + rd("question.txt") + w


def their_sha():
    out = {}
    for line in open(os.path.join(SRC, "runs", "prompt_sha256.txt")):
        h, p = line.split(); out[p.split("/")[0]] = h
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--verify", action="store_true"); ap.add_argument("--model"); ap.add_argument("--weights"); ap.add_argument("--out"); a = ap.parse_args()
    if a.verify:
        ref = their_sha(); bad = 0
        for mid, shape in MODELS.items():
            h = hashlib.sha256(build(mid).encode("utf-8")).hexdigest(); same = h == ref[shape]; bad += not same
            print(f"{mid}: rebuilt sha256 {h[:16]}...  theirs {ref[shape][:16]}...  {'IDENTICAL' if same else 'DIFFERENT'}")
        sys.exit(1 if bad else 0)
    if (a.model or a.weights) and a.out:
        p = build(a.model, a.weights)
        with open(a.out, "w", encoding="utf-8", newline="") as fh: fh.write(p)
        print(f"wrote {len(p):,} chars, sha256 {hashlib.sha256(p.encode('utf-8')).hexdigest()}")
    else:
        ap.print_help()
