#!/usr/bin/env python3
"""Task 7 baselines (layermap/PREREG.md), fixed before they are computed; no Astra call, no GPU.
Word baseline: for block l, detail score = mean over the detail's words and over attn2 to_k / to_v of |cos(t_w - mean_t, v1)|,
v1 = top right singular vector of that update (as content baseline 2, but per block). S words: spot, cheek, dot.
F words: star, forehead, badge. Prediction: the 3 highest-scoring blocks per detail.
Size baseline (secondary): the 3 blocks with the largest summed ||B @ A|| over their 8 pairs; the same for both details.
Usage: baseline_layermap.py --base base.safetensors --words words.npz --lora LORA --out F.json"""
import argparse, json, os, sys, warnings
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import lora_io
WS = {"S": ["spot", "cheek", "dot"], "F": ["star", "forehead", "badge"]}
ap = argparse.ArgumentParser(); [ap.add_argument(f"--{k}", required=True) for k in ("base", "words", "lora", "out")]; a = ap.parse_args()
warnings.filterwarnings("ignore", category=RuntimeWarning)
base, _ = lora_io.read(a.base); z = np.load(a.words, allow_pickle=False); words = list(z["words"]); X = z["vectors"].astype(np.float64)
gelu = lambda x: 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3))); te = "condition_embedder.text_embedder."
T = gelu(X @ base[te + "linear_1.weight"].T.astype(np.float64) + base[te + "linear_1.bias"]) @ base[te + "linear_2.weight"].T.astype(np.float64) + base[te + "linear_2.bias"]
T -= T.mean(0); T /= np.linalg.norm(T, axis=1, keepdims=True); L, _ = lora_io.read(a.lora)
def svd(l, m, p):
    A_ = L[f"transformer.blocks.{l}.{m}.{p}.lora_A.weight"].astype(np.float64); B_ = L[f"transformer.blocks.{l}.{m}.{p}.lora_B.weight"].astype(np.float64)
    qb, rb = np.linalg.qr(B_); qa, ra = np.linalg.qr(A_.T); u, s, vt = np.linalg.svd(rb @ ra.T); return s, qa @ vt[0]
score = {d: np.zeros(30) for d in WS}; size = np.zeros(30)
for l in range(30):
    for m in ("attn1", "attn2"):
        for p in ("to_q", "to_k", "to_v", "to_out.0"):
            s, v1 = svd(l, m, p); size[l] += np.sqrt((s ** 2).sum())
            if m == "attn2" and p in ("to_k", "to_v"):
                for d, ws in WS.items(): score[d][l] += np.mean([abs(T[words.index(w)] @ v1) for w in ws]) / 2
res = {"word": {d: [int(i) for i in np.argsort(-score[d])[:3]] for d in WS}, "size": [int(i) for i in np.argsort(-size)[:3]],
       "word_scores": {d: [round(float(x), 5) for x in score[d]] for d in WS}, "block_size": [round(float(x), 4) for x in size]}
print("word baseline:  S blocks", res["word"]["S"], " F blocks", res["word"]["F"]); print("size baseline:  blocks", res["size"])
json.dump(res, open(a.out, "w"), indent=1)
