#!/usr/bin/env python3
"""Public-LoRA task (PREREG A2): convert a ComfyUI-format Wan2.1 LoRA to this study's naming, float32, NO metadata, so
neither the file's bytes, its dtype, its tensor naming nor any metadata points to its source.
  diffusion_model.blocks.N.self_attn.{q,k,v,o}  -> transformer.blocks.N.attn1.{to_q,to_k,to_v,to_out.0}
  diffusion_model.blocks.N.cross_attn.{q,k,v,o} -> transformer.blocks.N.attn2.{...}
  diffusion_model.blocks.N.ffn.0 / ffn.2        -> transformer.blocks.N.ffn.net.0.proj / ffn.net.2
lora_A / lora_B kept. Refuses any key it cannot map, and any alpha tensor (none expected: scale 1).
Usage: convert_public.py IN.safetensors OUT.safetensors"""
import json, re, struct, sys
import numpy as np
from safetensors.numpy import save_file
from safetensors import safe_open
src, dst = sys.argv[1], sys.argv[2]; P = {"q": "to_q", "k": "to_k", "v": "to_v", "o": "to_out.0"}; out = {}
with safe_open(src, "pt") as f:
    for k in f.keys():
        m = re.fullmatch(r"diffusion_model\.blocks\.(\d+)\.(self_attn|cross_attn)\.([qkvo])\.(lora_[AB])\.weight", k)
        n = re.fullmatch(r"diffusion_model\.blocks\.(\d+)\.ffn\.([02])\.(lora_[AB])\.weight", k)
        if m: new = f"transformer.blocks.{m[1]}.{'attn1' if m[2] == 'self_attn' else 'attn2'}.{P[m[3]]}.{m[4]}.weight"
        elif n: new = f"transformer.blocks.{n[1]}.ffn.{'net.0.proj' if n[2] == '0' else 'net.2'}.{n[3]}.weight"
        else: raise SystemExit(f"unmapped key {k}")
        out[new] = f.get_tensor(k).float().numpy().astype(np.float32)
save_file(out, dst)
with open(dst, "rb") as fh: h = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
assert "__metadata__" not in h
print(len(out), "tensors; ranks", sorted({min(v.shape) for v in out.values()}), "; shapes", sorted({v.shape for v in out.values()}))
