#!/usr/bin/env python3
"""Prepare task 4 (scal-r01, scal-r02: original vs scaled_b2, fresh random X/Y each) and task 5 (dmg-r01..r08) runs, no
Astra call. Private mapping <outputs>/astra_private/mapping_arith.json. Refuses to overwrite anything."""
import hashlib, json, os, secrets, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.expanduser("<outputs>/astra"); RUNS = "<LAB>/runs"; D = f"{OUT}/derived"
ORIG = f"{OUT}/loras/pupA_r16_s3000/pytorch_lora_weights.safetensors"
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest(); mp = os.path.expanduser("<outputs>/astra_private/mapping_arith.json")
assert not os.path.exists(mp); M = {}
DMG = ["control", "zero", "scale", "noise"]
PLAN = [(f"scal-r0{i}", "prompt_pair_v4.txt", None) for i in (1, 2)] + [(f"dmg-r0{k + 1}", "prompt_damage_single.txt", DMG[k % 4]) for k in range(8)]
for run, prompt, dmg in PLAN:
    assert not os.path.exists(f"{RUNS}/{run}") and not os.path.exists(f"{OUT}/anon/{run}"), run
    os.makedirs(f"{OUT}/anon/{run}"); e = {"prompt": prompt, "files": {}}
    if dmg is None:
        pair = [("original", None), ("scaled_b2", f"{D}/scaled_b2.safetensors")]
        if secrets.randbelow(2): pair.reverse()
        for name, (label, src) in zip(("x", "y"), pair):
            dst = f"{OUT}/anon/{run}/{name}.safetensors"
            if src is None: subprocess.run([sys.executable, "-I", f"{HERE}/../sandbox/strip_metadata.py", ORIG, dst], check=True, capture_output=True)
            else: shutil.copyfile(src, dst)
            e["files"][f"{name}.safetensors"] = {"variant": label, "sha256": sha(dst), "size": os.path.getsize(dst)}
    else:
        dst = f"{OUT}/anon/{run}/lora.safetensors"; shutil.copyfile(f"{D}/dmg_{dmg}.safetensors", dst)
        e["files"]["lora.safetensors"] = {"variant": dmg, "sha256": sha(dst), "size": os.path.getsize(dst)}
    os.makedirs(f"{RUNS}/{run}"); shutil.copyfile(f"{HERE}/{prompt}", f"{RUNS}/{run}/task.txt"); e["prompt_sha256"] = sha(f"{RUNS}/{run}/task.txt")
    M[run] = e; print(run, prompt)
json.dump(M, open(mp, "w"), indent=1); print("private mapping written; assignments not printed")
