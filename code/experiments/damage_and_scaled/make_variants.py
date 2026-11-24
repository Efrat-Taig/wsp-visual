#!/usr/bin/env python3
"""Tasks 4 and 5 (arith/PREREG.md): test adapters made by arithmetic on pupA r16 3,000 (no GPU, no training).
Writes metadata-free float32 files to <outputs>/astra/derived/ (refuses to overwrite):
  scaled_b2.safetensors   every lora_B multiplied by 2 (task 4; the other adapter of the pair is the original)
  dmg_zero.safetensors    all A and B of the 8 pairs of block ZB set to 0
  dmg_scale.safetensors   lora_B of one pair (block SB, projection SP) multiplied by 10
  dmg_noise.safetensors   to every A and B of block NB, Gaussian noise with std equal to that tensor's own entry std
  dmg_control.safetensors the original, unmodified (metadata stripped, float32)
Choices from numpy default_rng(20261124): ZB, SB, NB three distinct blocks of 0-29, SP one of the 8 projections; noise
from default_rng(20261125). They are printed and must match PREREG."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import lora_io
SRC = os.path.expanduser("<outputs>/astra/loras/pupA_r16_s3000/pytorch_lora_weights.safetensors"); OUT = os.path.expanduser("<outputs>/astra/derived")
PROJ = [f"{a}.{p}" for a in ("attn1", "attn2") for p in ("to_q", "to_k", "to_v", "to_out.0")]
rng = np.random.default_rng(20261124); ZB, SB, NB = (int(x) for x in rng.choice(30, 3, replace=False)); SP = PROJ[int(rng.integers(8))]
print(f"zeroed block {ZB}; scaled layer blocks.{SB}.{SP} (B x10); noise block {NB}")
L, _ = lora_io.read(SRC); key = lambda b, p, m: f"transformer.blocks.{b}.{p}.lora_{m}.weight"
os.makedirs(OUT, exist_ok=True)
def save(name, T):
    p = os.path.join(OUT, name); assert not os.path.exists(p), p; lora_io.write(p, T); print("wrote", name)
save("scaled_b2.safetensors", {k: (2 * v if ".lora_B." in k else v.copy()) for k, v in L.items()})
save("dmg_control.safetensors", {k: v.copy() for k, v in L.items()})
T = {k: v.copy() for k, v in L.items()}
for p in PROJ:
    for m in "AB": T[key(ZB, p, m)] = np.zeros_like(T[key(ZB, p, m)])
save("dmg_zero.safetensors", T)
T = {k: v.copy() for k, v in L.items()}; T[key(SB, SP, "B")] = 10 * T[key(SB, SP, "B")]; save("dmg_scale.safetensors", T)
T = {k: v.copy() for k, v in L.items()}; nr = np.random.default_rng(20261125)
for p in PROJ:
    for m in "AB":
        t = T[key(NB, p, m)]; T[key(NB, p, m)] = (t + nr.normal(0, t.std(), t.shape)).astype(np.float32)
save("dmg_noise.safetensors", T)
