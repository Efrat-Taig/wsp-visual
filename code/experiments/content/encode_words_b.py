#!/usr/bin/env python3
"""Content route, preparation on machine B (content PREREG section 2; no Astra call). Two outputs:

1. words.npz: for each word of wordlist_10k.txt (fixed by rule, sha256 checked), the text encoder's output vector, the
   way the base pipeline encodes a prompt (umT5 encoder, bfloat16 as in WanPipeline, last hidden state), the word encoded
   ALONE (tokenizer adds </s>), then the MEAN over the word's own tokens (</s> excluded), cast to float32. Keys: "words"
   (unicode), "vectors" (10000 x 4096 float32), "n_tokens" (int).
2. base.safetensors: the part of the base transformer that reads text, float32 as stored, NO metadata:
   condition_embedder.text_embedder.* (4096 -> 1536 -> 1536) and, for every block, attn2.{to_q,to_k,to_v,to_out.0}.*,
   attn2.norm_q / norm_k, and norm2 (the norm before cross-attention).
Usage (training venv on B): encode_words_b.py --model ~/models/Wan2.1-T2V-1.3B-Diffusers --out ~/content_out
"""
import argparse, glob, hashlib, json, os, struct
import numpy as np, torch

WORDLIST_SHA = "7cde9c5fb56ae888980659f017cf251820df21a6f0706cc29f243d3994550241"
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--out", required=True); ap.add_argument("--batch", type=int, default=256)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
here = os.path.dirname(os.path.abspath(__file__)); raw = open(os.path.join(here, "wordlist_10k.txt"), "rb").read()
assert hashlib.sha256(raw).hexdigest() == WORDLIST_SHA, "word list differs from the pre-registered one"
words = raw.decode().split("\n")[:-1]; assert len(words) == 10000

# 1. words
from transformers import AutoTokenizer, UMT5EncoderModel
tok = AutoTokenizer.from_pretrained(a.model, subfolder="tokenizer")
enc = UMT5EncoderModel.from_pretrained(a.model, subfolder="text_encoder", torch_dtype=torch.bfloat16).to("cuda").eval()
vecs = np.zeros((len(words), 4096), np.float32); ntok = np.zeros(len(words), np.int32)
with torch.no_grad():
    for i in range(0, len(words), a.batch):
        b = words[i:i + a.batch]; t = tok(b, padding=True, return_tensors="pt", add_special_tokens=True)
        h = enc(t.input_ids.to("cuda"), attention_mask=t.attention_mask.to("cuda")).last_hidden_state.float().cpu().numpy()
        for j, w in enumerate(b):
            n = int(t.attention_mask[j].sum()) - 1                       # own tokens, </s> excluded
            assert t.input_ids[j, n].item() == tok.eos_token_id, (w, t.input_ids[j])
            vecs[i + j] = h[j, :n].mean(0); ntok[i + j] = n
np.savez(os.path.join(a.out, "words.npz"), words=np.array(words), vectors=vecs, n_tokens=ntok)
print("words.npz", vecs.shape, "tokens per word: mean", ntok.mean().round(2), "max", ntok.max(), "| finite", bool(np.isfinite(vecs).all()))
del enc; torch.cuda.empty_cache()

# 2. base subset
from safetensors import safe_open
from safetensors.torch import save_file
keep = lambda k: k.startswith("condition_embedder.text_embedder.") or (".attn2." in k) or (".norm2." in k)
T = {}
for f in sorted(glob.glob(os.path.join(a.model, "transformer", "*.safetensors"))):
    with safe_open(f, "pt") as s:
        for k in s.keys():
            if keep(k): T[k] = s.get_tensor(k).float().contiguous()
save_file(T, os.path.join(a.out, "base.safetensors"))                    # no metadata argument: none written
with open(os.path.join(a.out, "base.safetensors"), "rb") as fh:
    n = struct.unpack("<Q", fh.read(8))[0]; hdr = json.loads(fh.read(n))
assert "__metadata__" not in hdr
print("base.safetensors", len(T), "tensors,", sum(t.numel() for t in T.values()), "numbers; examples", sorted(T)[:3])
for fn in ("words.npz", "base.safetensors"):
    p = os.path.join(a.out, fn); print(fn, os.path.getsize(p), hashlib.sha256(open(p, "rb").read()).hexdigest())
