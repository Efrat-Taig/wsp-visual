#!/usr/bin/env python3
"""Prepare task 7 runs lmap-r01, lmap-r02 (PREREG), no Astra call: pupA r16 3,000 without metadata as lora.safetensors,
prompt verbatim; base.safetensors and words.npz (content) are added by run_layermap.sh. Refuses to overwrite anything."""
import hashlib, json, os, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.expanduser("<outputs>/astra"); RUNS = "<LAB>/runs"
SRC = f"{OUT}/loras/pupA_r16_s3000/pytorch_lora_weights.safetensors"
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest(); mp = os.path.expanduser("<outputs>/astra_private/mapping_layermap.json")
assert not os.path.exists(mp); M = {}
for run in ("lmap-r01", "lmap-r02"):
    assert not os.path.exists(f"{RUNS}/{run}") and not os.path.exists(f"{OUT}/anon/{run}"), run
    os.makedirs(f"{OUT}/anon/{run}"); dst = f"{OUT}/anon/{run}/lora.safetensors"
    subprocess.run([sys.executable, "-I", f"{HERE}/../sandbox/strip_metadata.py", SRC, dst], check=True, capture_output=True)
    os.makedirs(f"{RUNS}/{run}"); shutil.copyfile(f"{HERE}/prompt_layermap.txt", f"{RUNS}/{run}/task.txt")
    M[run] = {"source": "loras/pupA_r16_s3000", "sha256": sha(dst), "prompt_sha256": sha(f"{RUNS}/{run}/task.txt")}; print(run, "prepared")
json.dump(M, open(mp, "w"), indent=1); print("private mapping written")
