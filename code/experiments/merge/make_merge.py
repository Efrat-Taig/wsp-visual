#!/usr/bin/env python3
"""Task 6 (merge/PREREG.md): three adapters, all re-factored the same way, no GPU, no training.
  single_A = pupA r16 3,000;  single_B = pupB r16 3,000;  merge = pupA + pupB (the two updates summed per pair).
Each pair's update D = B @ A (for the merge D = B_A @ A_A + B_B @ A_B) is split by its SVD and truncated to rank 16:
B' = U_16 * sqrt(s_16), A' = sqrt(s_16) * V_16^T (float32, same tensor names, no metadata). The singles are exact
(rank <= 16); the merge loses whatever lies beyond rank 16, which is reported (retained energy).
Output: <outputs>/astra/derived/merge_{single_A,single_B,merge}.safetensors. Refuses to overwrite."""
import os, numpy as np
from safetensors.numpy import load_file, save_file
O = os.path.expanduser("<outputs>/astra"); L = lambda n: load_file(f"{O}/loras/{n}/pytorch_lora_weights.safetensors")
PA, PB = L("pupA_r16_s3000"), L("pupB_r16_s3000"); assert sorted(PA) == sorted(PB) and len(PA) == 480
def refactor(parts):
    out, kept = {}, []
    for ka in sorted(k for k in parts[0] if k.endswith("lora_A.weight")):
        kb = ka.replace("lora_A", "lora_B"); D = sum(p[kb].astype(np.float64) @ p[ka].astype(np.float64) for p in parts)
        U, s, Vt = np.linalg.svd(D, full_matrices=False); r = np.sqrt(s[:16])
        out[kb] = (U[:, :16] * r).astype(np.float32); out[ka] = (r[:, None] * Vt[:16]).astype(np.float32)
        kept.append((s[:16] ** 2).sum() / (s ** 2).sum())
    return out, np.array(kept)
for name, parts in [("single_A", [PA]), ("single_B", [PB]), ("merge", [PA, PB])]:
    p = f"{O}/derived/merge_{name}.safetensors"; assert not os.path.exists(p), p
    T, kept = refactor(parts); save_file(T, p)
    print(f"{name}: {len(T)} tensors; energy kept at rank 16: min {kept.min():.4f}, median {np.median(kept):.4f}")
