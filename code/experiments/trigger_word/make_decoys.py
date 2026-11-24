#!/usr/bin/env python3
"""Trigger-word recovery (PREREG section A1): the 20 invented decoy words, by a fixed rule, seeded. Uses the tokenizer and
wordfreq only; no text-encoder vector is computed here.

Forms (as the two real trigger words):
  Z  like "zorvik":  consonant vowel consonant consonant vowel consonant
  Q  like "quelmar": "qu" vowel consonant consonant vowel consonant
Consonants "bcdfghjklmnprstvwxz", vowels "aeiou". A candidate is kept if ALL hold:
  1. wordfreq 3.1.1 zipf_frequency == 0 in every wordfreq language (not a known word anywhere it covers);
  2. not in wordlist_10k.txt;
  3. the umT5 tokenizer (pinned Wan2.1-T2V-1.3B-Diffusers) splits it into exactly 2 pieces, like both triggers;
  4. it shares no piece with "zorvik" or "quelmar";
  5. not a trigger word and not already kept;
  6. it shares no piece with any word already kept (all 22 invented words have pairwise distinct pieces).
Draw candidates in order from numpy default_rng(20261124), alternating Z and Q, until 10 of each are kept.
Output: decoys.txt (20 words, in draw order) and invented.txt (the 22 invented words in a seeded shuffled order, as
appended to the word table). Usage: make_decoys.py --model <pinned model dir with tokenizer/>
"""
import argparse, os
import numpy as np
from transformers import AutoTokenizer
from wordfreq import zipf_frequency, available_languages

HERE = os.path.dirname(os.path.abspath(__file__)); TRIG = ["zorvik", "quelmar"]
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model, subfolder="tokenizer")
pieces = lambda w: tok(w, add_special_tokens=False).input_ids
TP = set(sum((pieces(w) for w in TRIG), [])); assert all(len(pieces(w)) == 2 for w in TRIG)
LANGS = sorted(available_languages()); W10K = set(open(os.path.join(HERE, "..", "content", "wordlist_10k.txt")).read().split())
C, V = "bcdfghjklmnprstvwxz", "aeiou"; rng = np.random.default_rng(20261124)
ch = lambda s: s[rng.integers(len(s))]
kept = {"Z": [], "Q": []}; KP = set(); tried = 0; form = "Z"
while min(len(v) for v in kept.values()) < 10:
    w = (ch(C) + ch(V) + ch(C) + ch(C) + ch(V) + ch(C)) if form == "Z" else ("qu" + ch(V) + ch(C) + ch(C) + ch(V) + ch(C))
    tried += 1
    ok = (len(kept[form]) < 10 and w not in TRIG and w not in kept["Z"] + kept["Q"] and w not in W10K
          and len(pieces(w)) == 2 and not (set(pieces(w)) & TP) and not (set(pieces(w)) & KP) and all(zipf_frequency(w, l) == 0 for l in LANGS))
    if ok: kept[form].append(w); KP |= set(pieces(w))
    form = "Q" if form == "Z" else "Z"
decoys = [w for pair in zip(kept["Z"], kept["Q"]) for w in pair]
invented = list(np.random.default_rng(20261125).permutation(decoys + TRIG))
open(os.path.join(HERE, "decoys.txt"), "w").write("\n".join(decoys) + "\n")
open(os.path.join(HERE, "invented.txt"), "w").write("\n".join(invented) + "\n")
print(f"candidates drawn {tried}; languages checked {len(LANGS)}")
for w in decoys: print(f"  {w:9s} {tok.convert_ids_to_tokens(pieces(w))}")
print("table order of the 22 invented words: (written to invented.txt)")
