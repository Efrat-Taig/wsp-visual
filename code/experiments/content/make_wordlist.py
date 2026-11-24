#!/usr/bin/env python3
"""Regenerate the fixed 10,000-word list used by the word route (not included in this repository).

Source: wordfreq 3.1.1 (https://github.com/rspeer/wordfreq; code Apache-2.0, word frequency data CC BY-SA 4.0).
Rule (pre-registered): top_n_list("en", 30000), keep words that are alphabetic and at least 3 letters long, take the
first 10,000. Nothing added or removed by hand. The output must match the pre-registered sha256 below.
Usage: pip install wordfreq==3.1.1 && python make_wordlist.py [--out wordlist_10k.txt]
"""
import argparse, hashlib, importlib.metadata
from wordfreq import top_n_list

SHA256 = "7cde9c5fb56ae888980659f017cf251820df21a6f0706cc29f243d3994550241"
ap = argparse.ArgumentParser(); ap.add_argument("--out", default="wordlist_10k.txt"); a = ap.parse_args()
v = importlib.metadata.version("wordfreq"); assert v == "3.1.1", f"wordfreq {v}: the pre-registered list needs 3.1.1"
words = [w for w in top_n_list("en", 30000) if w.isalpha() and len(w) >= 3][:10000]
txt = "\n".join(words) + "\n"; h = hashlib.sha256(txt.encode()).hexdigest()
assert len(words) == 10000 and h == SHA256, f"sha256 {h} differs from the pre-registered {SHA256}"
open(a.out, "w").write(txt); print(f"wrote {a.out}: {len(words)} words, sha256 {h} (matches the pre-registration)")
