#!/usr/bin/env python3
"""Rewrite a .safetensors file with NO metadata (the header's __metadata__ can name the training run, paths, captions)
and an anonymous output name. Tensors are copied bit-for-bit; prints the header keys before and after.
Usage: strip_metadata.py IN.safetensors OUT.safetensors"""
import json, struct, sys
src, dst = sys.argv[1], sys.argv[2]
with open(src, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]; hdr = json.loads(f.read(n)); body = f.read()
print("before: metadata keys", sorted((hdr.get("__metadata__") or {}).keys()), "| tensors", len([k for k in hdr if k != "__metadata__"]))
hdr.pop("__metadata__", None)
h = json.dumps(hdr, separators=(",", ":")).encode(); h += b" " * (-len(h) % 8)
with open(dst, "wb") as f:
    f.write(struct.pack("<Q", len(h))); f.write(h); f.write(body)
with open(dst, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]; chk = json.loads(f.read(n))
assert "__metadata__" not in chk and set(chk) == set(hdr)
print("after: metadata keys [] | tensors", len(chk), "->", dst)
