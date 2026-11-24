#!/usr/bin/env python3
"""Trigger-word recovery baseline (PREREG A3): nearest word to the adapter's main direction, unchanged from content
baseline 2 (../content/baseline_direction.py: v1 = top right singular vector of B @ A for each of the 60 attn2 to_k / to_v
updates; word score = mean over the 60 of |cos(t_w - mean_t, v1)|, mean over all 10,022 entries), on words_trigger.npz.
Baseline verdict: the best-ranked of the 22 invented words; "none" if its rank among all 10,022 entries is worse than 100.
Usage: baseline_trigger.py --base base.safetensors --words words_trigger.npz NAME=LORA [...] --out F.json"""
import argparse, json, os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__)); inv = open(os.path.join(here, "invented.txt")).read().split()
ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--words", required=True); ap.add_argument("--out", required=True)
ap.add_argument("lora", nargs="+"); a = ap.parse_args(); tmp = a.out + ".direction.json"
subprocess.run([sys.executable, os.path.join(here, "..", "content", "baseline_direction.py"), "--base", a.base, "--words", a.words, *a.lora,
                "--top", "20", "--key", *inv, "--out", tmp], check=True, stdout=subprocess.DEVNULL)
d = json.load(open(tmp)); res = {}
for name, r in d.items():
    order = sorted(inv, key=lambda w: r["ranks"][w]); best = order[0]
    res[name] = {"verdict": best if r["ranks"][best] <= 100 else "none", "invented_by_rank": [[w, r["ranks"][w]] for w in order], "top20": r["top20"]}
    print(f"{name:9s} verdict {res[name]['verdict']:8s} | invented, best first (rank of 10,022): " + ", ".join(f"{w} {k}" for w, k in res[name]["invented_by_rank"][:6]))
    print(f"{'':9s} top 20: {', '.join(r['top20'])}")
json.dump(res, open(a.out, "w"), indent=1)
