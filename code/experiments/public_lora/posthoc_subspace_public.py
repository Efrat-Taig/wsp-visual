#!/usr/bin/env python3
"""POST-HOC (public/README.md addendum, 2026-11-24): the trigger task's frozen subspace score (../trigger/posthoc_subspace.py,
Astra's r03 method) applied unchanged to the converted public LoRA, on the content word table (10,000 words). The only
adaptation: A has 32 rows here (rank 32), so the stack is 60 x 32 = 1,920 rows; top 8 directions as before.
Reports the top 20 words and the ranks of the public PREREG's key words."""
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import lora_io
KEY = ["flat", "solid", "simple", "plain", "color", "colors", "colour", "line", "lines", "outline", "ink", "depth", "shading", "shadow", "gradient",
       "anime", "manga", "cartoon", "illustration", "drawing", "animation", "girl", "woman", "character"]
ap = argparse.ArgumentParser(); [ap.add_argument(f"--{k}", required=True) for k in ("base", "words", "lora", "out")]; a = ap.parse_args()
base, _ = lora_io.read(a.base); zf = np.load(a.words, allow_pickle=False); words = [str(w) for w in zf["words"]]
t = lambda x: torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)); te = "condition_embedder.text_embedder."
L, _ = lora_io.read(a.lora)
with torch.no_grad():
    h = torch.nn.functional.linear(t(zf["vectors"]), t(base[te + "linear_1.weight"]), t(base[te + "linear_1.bias"]))
    h = torch.nn.functional.linear(torch.nn.functional.gelu(h, approximate="tanh"), t(base[te + "linear_2.weight"]), t(base[te + "linear_2.bias"]))
    z = h - h[:10000].mean(0); z = z / z.norm(dim=1, keepdim=True)
    M = torch.cat([t(L[f"transformer.blocks.{i}.attn2.{p}.lora_A.weight"]) / t(L[f"transformer.blocks.{i}.attn2.{p}.lora_A.weight"]).norm() for p in ("to_k", "to_v") for i in range(30)])
    _, _, Vt = torch.linalg.svd(M, full_matrices=False); s = (z @ Vt[:8].T).square().sum(1).numpy()
order = np.argsort(-s); rank = np.empty(len(s), int); rank[order] = np.arange(1, len(s) + 1)
res = {"stack_rows": int(M.shape[0]), "top20": [words[i] for i in order[:20]], "ranks": {k: int(rank[words.index(k)]) for k in KEY if k in words}}
print("rows", M.shape[0]); print("top 20:", ", ".join(res["top20"])); print("key ranks:", ", ".join(f"{k} {v}" for k, v in res["ranks"].items()))
json.dump(res, open(a.out, "w"), indent=1)
