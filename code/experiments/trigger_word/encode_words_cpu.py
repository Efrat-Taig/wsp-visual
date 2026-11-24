#!/usr/bin/env python3
"""Trigger-word recovery (PREREG A2), on a CPU machine; no Astra call. The word table with the 22 invented words.

Same procedure as ../content/encode_words_b.py (the content word table, made on machine B's GPU): the pinned
Wan2.1-T2V-1.3B-Diffusers tokenizer and umT5 text encoder (float32 on the CPU, amendment 2; B used bfloat16 on its GPU), each word encoded ALONE (tokenizer adds </s>),
last hidden state, MEAN over the word's own tokens (</s> excluded), float32. Here on the CPU, for all 10,022 entries:
the 10,000 words of wordlist_10k.txt (sha256 checked) followed by the 22 words of invented.txt (in its order), so every
vector in the table comes from the same run.

Check (pre-registered): the CPU vectors of the 10,000 words against B's GPU table (words.npz). Accept if the median
cosine is >= 0.999 and the minimum >= 0.99; otherwise stop and report (no table written).
Output: words_trigger.npz with "words" (unicode), "vectors" (10022 x 4096 float32), "n_tokens" (int32), "invented" (bool).
Usage: encode_words_cpu.py --model <pinned model dir> --gpu-table words.npz --out DIR
"""
import argparse, hashlib, os, time
import numpy as np, torch
from transformers import AutoTokenizer, UMT5EncoderModel

WORDLIST_SHA = "7cde9c5fb56ae888980659f017cf251820df21a6f0706cc29f243d3994550241"
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--gpu-table", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--batch", type=int, default=128); a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__)); raw = open(os.path.join(here, "..", "content", "wordlist_10k.txt"), "rb").read()
assert hashlib.sha256(raw).hexdigest() == WORDLIST_SHA, "word list differs from the pre-registered one"
eng = raw.decode().split("\n")[:-1]; inv = open(os.path.join(here, "invented.txt")).read().split()
assert len(eng) == 10000 and len(inv) == 22 and not set(inv) & set(eng)
words = eng + inv
torch.set_num_threads(os.cpu_count())
tok = AutoTokenizer.from_pretrained(a.model, subfolder="tokenizer")
enc = UMT5EncoderModel.from_pretrained(a.model, subfolder="text_encoder", torch_dtype=torch.float32).eval()   # amendment 2: CPU bfloat16 is inaccurate
vecs = np.zeros((len(words), 4096), np.float32); ntok = np.zeros(len(words), np.int32); t0 = time.time()
with torch.no_grad():
    for i in range(0, len(words), a.batch):
        b = words[i:i + a.batch]; t = tok(b, padding=True, return_tensors="pt", add_special_tokens=True)
        h = enc(t.input_ids, attention_mask=t.attention_mask).last_hidden_state.float().numpy()
        for j, w in enumerate(b):
            n = int(t.attention_mask[j].sum()) - 1                       # own tokens, </s> excluded
            assert t.input_ids[j, n].item() == tok.eos_token_id, (w, t.input_ids[j])
            vecs[i + j] = h[j, :n].mean(0); ntok[i + j] = n
        if i // a.batch % 10 == 0: print(f"{i + len(b)}/{len(words)} words, {time.time() - t0:.0f} s", flush=True)
assert np.isfinite(vecs).all()
g = np.load(a.gpu_table, allow_pickle=False); assert list(g["words"]) == eng and (g["n_tokens"] == ntok[:10000]).all()
G = g["vectors"].astype(np.float64); C = vecs[:10000].astype(np.float64)
cos = (G * C).sum(1) / np.linalg.norm(G, axis=1) / np.linalg.norm(C, axis=1)
rel = np.linalg.norm(G - C, axis=1) / np.linalg.norm(G, axis=1)
print(f"CPU vs GPU table, 10,000 words: cosine median {np.median(cos):.6f}, min {cos.min():.6f} ({eng[int(cos.argmin())]}); relative difference median {np.median(rel):.4f}, max {rel.max():.4f}")
ok = np.median(cos) >= 0.999 and cos.min() >= 0.99
print("CHECK", "PASSED" if ok else "FAILED: no table written")
if ok:
    os.makedirs(a.out, exist_ok=True); p = os.path.join(a.out, "words_trigger.npz")
    np.savez(p, words=np.array(words), vectors=vecs, n_tokens=ntok, invented=np.array([False] * 10000 + [True] * 22))
    print(p, os.path.getsize(p), hashlib.sha256(open(p, "rb").read()).hexdigest())
    print("invented words:", ", ".join(f"{w} ({n} tokens)" for w, n in zip(inv, ntok[10000:])))
