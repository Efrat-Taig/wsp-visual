#!/usr/bin/env python3
"""POST-HOC check (trigger/PREREG.md, addendum after the runs): Astra's final scoring method from trig-r03 (turn 6),
frozen as a fixed non-LLM computation and applied unchanged to every adapter. Not pre-registered: the method was chosen
by Astra while looking at the pupB adapter, after trying many variants.
  h  = text projection of all 10,022 word vectors (linear_1, GELU tanh, linear_2; float32 torch, as Astra ran it)
  z  = h - mean of the 10,000 English rows, each row normalised to length 1
  M  = the 60 attn2 to_k then to_v lora_A matrices (16 x 1536), each divided by its own Frobenius norm, stacked: 960 x 1536
       (order: to_k blocks 0..29, then to_v blocks 0..29)
  score(w) = sum over the top 8 right singular vectors v_i of M of (z_w . v_i)^2
Verdict rule (same as the baseline's): best-ranked invented word, "none" if its rank among 10,022 is worse than 100.
Usage: posthoc_subspace.py --base base.safetensors --words words_trigger.npz NAME=LORA [...] --out F.json"""
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import lora_io
ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--words", required=True); ap.add_argument("--out", required=True)
ap.add_argument("lora", nargs="+"); a = ap.parse_args()
base, _ = lora_io.read(a.base); zf = np.load(a.words, allow_pickle=False); words = np.asarray(zf["words"]); inv = np.flatnonzero(zf["invented"])
t = lambda x: torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)); te = "condition_embedder.text_embedder."
with torch.no_grad():
    h = torch.nn.functional.linear(t(zf["vectors"]), t(base[te + "linear_1.weight"]), t(base[te + "linear_1.bias"]))
    h = torch.nn.functional.linear(torch.nn.functional.gelu(h, approximate="tanh"), t(base[te + "linear_2.weight"]), t(base[te + "linear_2.bias"]))
    z = h - h[:10000].mean(0); z = z / z.norm(dim=1, keepdim=True)
res = {}
for spec in a.lora:
    name, path = spec.split("=", 1); L, _ = lora_io.read(path)
    with torch.no_grad():
        M = torch.cat([t(L[f"transformer.blocks.{i}.attn2.{p}.lora_A.weight"]) / t(L[f"transformer.blocks.{i}.attn2.{p}.lora_A.weight"]).norm()
                       for p in ("to_k", "to_v") for i in range(30)])
        _, _, Vt = torch.linalg.svd(M, full_matrices=False); s = (z @ Vt[:8].T).square().sum(1).numpy()
    rank = {str(words[j]): int(1 + np.sum(s > s[j])) for j in inv}; order = sorted(rank, key=rank.get); best = order[0]
    res[name] = {"verdict": best if rank[best] <= 100 else "none", "invented_by_rank": [[w, rank[w], round(float(s[list(words).index(w)]), 7)] for w in order],
                 "top12": [str(words[j]) for j in np.argsort(-s)[:12]]}
    print(f"{name:7s} verdict {res[name]['verdict']:8s} | " + ", ".join(f"{w} {k}" for w, k, _ in res[name]["invented_by_rank"]))
    print(f"{'':7s} top 12: {', '.join(res[name]['top12'])}")
json.dump(res, open(a.out, "w"), indent=1)
