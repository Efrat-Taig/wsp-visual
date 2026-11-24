#!/usr/bin/env python3
"""Non-LLM baseline for the content route (PREREG part A, fixed before computation).

For each LoRA and word w: t_w = text_embedder(vector_w) (linear_1, GELU tanh, linear_2);
per block l: V_l(w) = W_v,l t_w + b_v,l (base), dV_l(w) = B_v,l A_v,l t_w (LoRA, scale 1);
score s(w) = mean over the 30 blocks of |dV_l(w)| / |V_l(w)|. Words ranked by s (rank 1 = largest change).
Reported: rank of each key word, their median rank, the top 20 words, and a null for the median key-word rank
(1,000 random sets of the same number of words: chance level).
"Word-level signal present" (pre-registered): median key-word rank <= 1,000 (top 10 %) for a real LoRA and not for noise.
Usage: baseline_words.py --base base.safetensors --words words.npz NAME=LORA.safetensors [...] [--out F]
"""
import argparse, json, os, sys, warnings
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import lora_io

KEY = ["spot", "cheek", "white", "cream", "badge", "star", "diamond", "blue", "green", "eyes", "orange", "grey"]
ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--words", required=True); ap.add_argument("--out")
ap.add_argument("lora", nargs="+"); a = ap.parse_args()
warnings.filterwarnings("ignore", category=RuntimeWarning)   # macOS Accelerate raises spurious FP flags in matmul; results are checked finite below
base, _ = lora_io.read(a.base); z = np.load(a.words, allow_pickle=False); words = list(z["words"]); X = z["vectors"].astype(np.float64)
gelu = lambda x: 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))
te = "condition_embedder.text_embedder."
T = gelu(X @ base[te + "linear_1.weight"].T.astype(np.float64) + base[te + "linear_1.bias"]) @ base[te + "linear_2.weight"].T.astype(np.float64) + base[te + "linear_2.bias"]
assert np.isfinite(T).all()
Vn = [np.linalg.norm(T @ base[f"blocks.{l}.attn2.to_v.weight"].T.astype(np.float64) + base[f"blocks.{l}.attn2.to_v.bias"], axis=1) for l in range(30)]
idx = {w: i for i, w in enumerate(words)}; key = [k for k in KEY if k in idx]; rng = np.random.default_rng(0)
null = np.array([np.median(rng.choice(len(words), len(key), replace=False) + 1) for _ in range(1000)])
res = {}
for spec in a.lora:
    name, path = spec.split("=", 1); L, _ = lora_io.read(path); s = np.zeros(len(words))
    for l in range(30):
        p = f"transformer.blocks.{l}.attn2.to_v."
        dV = (T @ L[p + "lora_A.weight"].T.astype(np.float64)) @ L[p + "lora_B.weight"].T.astype(np.float64)
        s += np.linalg.norm(dV, axis=1) / Vn[l]
    s /= 30; assert np.isfinite(s).all()
    order = np.argsort(-s); rank = np.empty(len(words), int); rank[order] = np.arange(1, len(words) + 1)
    kr = {k: int(rank[idx[k]]) for k in key}; med = float(np.median(list(kr.values())))
    res[name] = {"key_ranks": kr, "median_key_rank": med, "p_null_le": float((null <= med).mean()), "signal": med <= 1000,
                 "top20": [words[i] for i in order[:20]], "score_top1": float(s[order[0]]), "score_median": float(np.median(s))}
    print(f"{name:12s} median key rank {med:7.1f} (chance: P(null <= it) = {res[name]['p_null_le']:.3f}; signal {res[name]['signal']})")
    print(f"{'':12s} key ranks {kr}")
    print(f"{'':12s} top 20: {', '.join(res[name]['top20'])}")
if a.out: json.dump({"key": key, "null_median_rank_mean": float(null.mean()), "results": res}, open(a.out, "w"), indent=1)
