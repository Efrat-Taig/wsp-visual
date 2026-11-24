#!/usr/bin/env python3
"""Trigger-word table, option A (PREREG amendment 3); CPU, no Astra call.

Rows 0..9999: machine B's GPU table (words.npz from the content runs), byte for byte.
Rows 10000..10021: the 22 words of invented.txt (in its order), encoded on the CPU by the content procedure (pinned
tokenizer + umT5 encoder, each word alone, last hidden state, mean over its own tokens, </s> excluded) in float32.
Check: the same 22 words encoded in float64 (separate process, `--dtype float64 --vec-out`); each float32 vector must
have cosine >= 0.99999 to its float64 vector, with equal token counts. Otherwise no table is written.

Usage:
  build_table_a.py --model DIR --dtype float64 --vec-out f64.npz          (reference vectors only)
  build_table_a.py --model DIR --dtype float32 --ref f64.npz --gpu-table words.npz --out DIR
"""
import argparse, hashlib, os
import numpy as np, torch
from transformers import AutoTokenizer, UMT5EncoderModel

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--dtype", required=True, choices=["float32", "float64"])
ap.add_argument("--vec-out"); ap.add_argument("--ref"); ap.add_argument("--gpu-table"); ap.add_argument("--out"); a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__)); inv = open(os.path.join(here, "invented.txt")).read().split(); assert len(inv) == 22
torch.set_num_threads(os.cpu_count()); dt = getattr(torch, a.dtype)
tok = AutoTokenizer.from_pretrained(a.model, subfolder="tokenizer")
enc = UMT5EncoderModel.from_pretrained(a.model, subfolder="text_encoder", torch_dtype=dt).eval()
vecs = np.zeros((22, 4096), np.float64); ntok = np.zeros(22, np.int32)
with torch.no_grad():
    t = tok(inv, padding=True, return_tensors="pt", add_special_tokens=True)
    h = enc(t.input_ids, attention_mask=t.attention_mask).last_hidden_state.double().numpy()
    for j, w in enumerate(inv):
        n = int(t.attention_mask[j].sum()) - 1
        assert t.input_ids[j, n].item() == tok.eos_token_id, (w, t.input_ids[j])
        vecs[j] = h[j, :n].mean(0); ntok[j] = n
assert np.isfinite(vecs).all()
if a.dtype == "float64":
    np.savez(a.vec_out, words=np.array(inv), vectors=vecs, n_tokens=ntok); print("float64 reference written:", a.vec_out); raise SystemExit
ref = np.load(a.ref); assert list(ref["words"]) == inv
R = ref["vectors"]; cos = (R * vecs).sum(1) / np.linalg.norm(R, axis=1) / np.linalg.norm(vecs, axis=1)
print("float32 vs float64, 22 invented words:", ", ".join(f"{w} {c:.7f}" for w, c in zip(inv, cos)))
print(f"min cosine {cos.min():.7f}; token counts {sorted(set(ntok.tolist()))}; float64 token counts equal: {(ref['n_tokens'] == ntok).all()}")
g = np.load(a.gpu_table, allow_pickle=False)
ok = cos.min() >= 0.99999 and (ref["n_tokens"] == ntok).all() and (ntok == 2).all() and len(g["words"]) == 10000 and not set(inv) & set(g["words"])
print("CHECK", "PASSED" if ok else "FAILED: no table written")
if ok:
    os.makedirs(a.out, exist_ok=True); p = os.path.join(a.out, "words_trigger.npz")
    np.savez(p, words=np.concatenate([g["words"], np.array(inv)]), vectors=np.concatenate([g["vectors"], vecs.astype(np.float32)]),
             n_tokens=np.concatenate([g["n_tokens"], ntok]).astype(g["n_tokens"].dtype), invented=np.array([False] * 10000 + [True] * 22))
    t2 = np.load(p); assert (t2["vectors"][:10000] == g["vectors"]).all() and t2["vectors"].dtype == g["vectors"].dtype
    print(p, os.path.getsize(p), hashlib.sha256(open(p, "rb").read()).hexdigest())
