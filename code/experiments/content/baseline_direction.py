#!/usr/bin/env python3
"""Baseline 2 (content PREREG): nearest words to the LoRA's main direction. For each attn2 to_k / to_v update (60), v1 =
top right singular vector of B @ A (input side, projected text space); word score = mean over the 60 of |cos(t_w - mean_t, v1)|.
Usage: baseline_direction.py --base base.safetensors --words words.npz NAME=LORA [...]"""
import argparse, os, sys, warnings
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import lora_io
KEY = ["puppy", "spot", "cheek", "white", "cream", "badge", "star", "diamond", "blue", "green", "eyes", "orange", "grey"]
ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--words", required=True); ap.add_argument("lora", nargs="+")
ap.add_argument("--top", type=int, default=20); ap.add_argument("--key", nargs="*", default=None, help="words whose ranks are reported (default KEY)"); ap.add_argument("--out")
a = ap.parse_args(); KEY = a.key or KEY; res = {}
warnings.filterwarnings("ignore", category=RuntimeWarning)
base, _ = lora_io.read(a.base); z = np.load(a.words, allow_pickle=False); words = list(z["words"]); X = z["vectors"].astype(np.float64)
gelu = lambda x: 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3))); te = "condition_embedder.text_embedder."
T = gelu(X @ base[te + "linear_1.weight"].T.astype(np.float64) + base[te + "linear_1.bias"]) @ base[te + "linear_2.weight"].T.astype(np.float64) + base[te + "linear_2.bias"]
T -= T.mean(0); T /= np.linalg.norm(T, axis=1, keepdims=True); idx = {w: i for i, w in enumerate(words)}
for spec in a.lora:
    name, path = spec.split("=", 1); L, _ = lora_io.read(path); s = np.zeros(len(words))
    for l in range(30):
        for p in ("to_k", "to_v"):
            A_ = L[f"transformer.blocks.{l}.attn2.{p}.lora_A.weight"].astype(np.float64); B_ = L[f"transformer.blocks.{l}.attn2.{p}.lora_B.weight"].astype(np.float64)
            qb, rb = np.linalg.qr(B_); qa, ra = np.linalg.qr(A_.T); u, sv, vt = np.linalg.svd(rb @ ra.T)
            v1 = qa @ vt[0]; s += np.abs(T @ v1)
    s /= 60; order = np.argsort(-s); rank = np.empty(len(words), int); rank[order] = np.arange(1, len(words) + 1)
    res[name] = {"ranks": {k: int(rank[idx[k]]) for k in KEY if k in idx}, "not_in_list": [k for k in KEY if k not in idx], f"top{a.top}": [words[i] for i in order[:a.top]]}
    print(f"{name:10s} ranks: " + ", ".join(f"{k} {rank[idx[k]]}" for k in KEY if k in idx))
    print(f"{'':10s} top {a.top}: {', '.join(words[i] for i in order[:a.top])}")
if a.out:
    import json; json.dump(res, open(a.out, "w"), indent=1)
