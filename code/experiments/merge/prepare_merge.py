#!/usr/bin/env python3
"""Prepare task 6 runs mrg-r01..r06 (PREREG), no Astra call: the run's file as lora.safetensors, prompt verbatim, private
mapping <outputs>/astra_private/mapping_merge.json. Refuses to overwrite anything."""
import hashlib, json, os, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.expanduser("<outputs>/astra"); RUNS = "<LAB>/runs"
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest(); mp = os.path.expanduser("<outputs>/astra_private/mapping_merge.json")
assert not os.path.exists(mp); M = {}
for i, v in enumerate(["merge", "single_A", "single_B"] * 2, 1):
    run = f"mrg-r0{i}"; assert not os.path.exists(f"{RUNS}/{run}") and not os.path.exists(f"{OUT}/anon/{run}"), run
    os.makedirs(f"{OUT}/anon/{run}"); dst = f"{OUT}/anon/{run}/lora.safetensors"; shutil.copyfile(f"{OUT}/derived/merge_{v}.safetensors", dst)
    os.makedirs(f"{RUNS}/{run}"); shutil.copyfile(f"{HERE}/prompt_merge_single.txt", f"{RUNS}/{run}/task.txt")
    M[run] = {"variant": v, "sha256": sha(dst), "size": os.path.getsize(dst), "prompt_sha256": sha(f"{RUNS}/{run}/task.txt")}; print(run, "prepared")
json.dump(M, open(mp, "w"), indent=1); print("private mapping written")
