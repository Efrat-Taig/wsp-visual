"""Read / write .safetensors LoRA files with numpy only (F32, F16, BF16). No torch or safetensors package needed."""
import json, struct
import numpy as np

_DT = {"F32": np.dtype("<f4"), "F16": np.dtype("<f2"), "BF16": np.dtype("<u2")}


def read(path):
    """-> (dict name -> float32 array, metadata dict or None)"""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; hdr = json.loads(f.read(n)); body = f.read()
    meta = hdr.pop("__metadata__", None); out = {}
    for k, v in hdr.items():
        a, b = v["data_offsets"]; raw = np.frombuffer(body[a:b], _DT[v["dtype"]])
        if v["dtype"] == "BF16": raw = (raw.astype(np.uint32) << 16).view(np.float32)
        out[k] = raw.astype(np.float32).reshape(v["shape"])
    return out, meta


def write(path, tensors, metadata=None):
    """F32, tensors in sorted name order; metadata omitted unless given."""
    hdr, off, names = {}, 0, sorted(tensors)
    if metadata: hdr["__metadata__"] = metadata
    for k in names:
        a = np.ascontiguousarray(tensors[k], dtype="<f4"); hdr[k] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [off, off + a.nbytes]}; off += a.nbytes
    h = json.dumps(hdr, separators=(",", ":")).encode(); h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h))); f.write(h)
        for k in names: f.write(np.ascontiguousarray(tensors[k], dtype="<f4").tobytes())


def pairs(t):
    """-> list of (layer name, A [r x in], B [out x r]) for every LoRA pair, in block / module order."""
    import re
    key = lambda s: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", s)]
    out = []
    for k in sorted((k for k in t if k.endswith("lora_A.weight")), key=key):
        out.append((k[: -len(".lora_A.weight")], t[k], t[k.replace("lora_A", "lora_B")]))
    return out


def svals(A, B):
    """Singular values of B @ A without forming it (rank r): QR of both factors, SVD of the r x r core."""
    qb, rb = np.linalg.qr(B.astype(np.float64)); qa, ra = np.linalg.qr(A.T.astype(np.float64))
    return np.linalg.svd(np.einsum("ij,kj->ik", rb, ra), compute_uv=False)
