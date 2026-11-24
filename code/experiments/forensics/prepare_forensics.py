#!/usr/bin/env python3
"""Prepare the forensics runs (PREREG B2), no Astra call: five metadata-free float32 copies per run, assigned to the
letters a-e by a fresh random permutation (secrets), the private mapping <outputs>/astra_private/mapping_forensics.json,
run folders with the prompt verbatim. Refuses to overwrite anything."""
import hashlib, json, os, secrets, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.expanduser("<outputs>/astra"); RUNS = "<LAB>/runs"
SRC = {"healthy": f"{OUT}/loras/pupA_r16_s3000/pytorch_lora_weights.safetensors", "noise": f"{OUT}/noise/noise_global.safetensors",
       **{k: f"{OUT}/forensics/src/{k}/pytorch_lora_weights.safetensors" for k in ("burned", "bug", "noclass")}}
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest(); mp = os.path.expanduser("<outputs>/astra_private/mapping_forensics.json")
assert not os.path.exists(mp); M = {}
for run in ("for-r01", "for-r02"):
    assert not os.path.exists(f"{RUNS}/{run}") and not os.path.exists(f"{OUT}/anon/{run}"), run
    os.makedirs(f"{OUT}/anon/{run}"); names = list(SRC); order = []
    while names: order.append(names.pop(secrets.randbelow(len(names))))
    e = {"files": {}}
    for letter, label in zip("abcde", order):
        dst = f"{OUT}/anon/{run}/{letter}.safetensors"
        subprocess.run([sys.executable, "-I", f"{HERE}/../sandbox/strip_metadata.py", SRC[label], dst], check=True, capture_output=True)
        e["files"][f"{letter}.safetensors"] = {"adapter": label, "source": os.path.relpath(SRC[label], OUT), "sha256": sha(dst), "size": os.path.getsize(dst)}
    os.makedirs(f"{RUNS}/{run}"); shutil.copyfile(f"{HERE}/prompt_forensics.txt", f"{RUNS}/{run}/task.txt"); e["prompt_sha256"] = sha(f"{RUNS}/{run}/task.txt")
    M[run] = e; print(run, "prepared")
json.dump(M, open(mp, "w"), indent=1); print("private mapping written; assignments not printed")
