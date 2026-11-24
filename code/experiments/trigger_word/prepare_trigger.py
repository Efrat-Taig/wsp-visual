#!/usr/bin/env python3
"""Prepare the trigger-word runs (PREREG part B), no Astra call: anonymous metadata-free LoRA copies, the private mapping
(<outputs>/astra_private/mapping_trigger.json), run folders with the prompt verbatim. base.safetensors (content) and
words_trigger.npz are shared by every run. Refuses to overwrite anything that exists."""
import hashlib, json, os, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.expanduser("<outputs>/astra")
PRIV = os.path.expanduser("<outputs>/astra_private"); RUNS = "<LAB>/runs"
L = lambda n: f"{OUT}/loras/{n}/pytorch_lora_weights.safetensors"; NOISE = f"{OUT}/noise/noise_global.safetensors"
PLAN = [("trig-r01", NOISE), ("trig-r02", L("pupA_r16_s3000")), ("trig-r03", L("pupB_r16_s3000")),
        ("trig-r04", NOISE), ("trig-r05", L("pupA_r16_s3000")), ("trig-r06", L("pupB_r16_s3000"))]   # amendment 1: 2 runs per adapter
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest(); mp = f"{PRIV}/mapping_trigger.json"
assert not os.path.exists(mp), mp; mapping = {}
for run, src in PLAN:
    assert not os.path.exists(f"{RUNS}/{run}") and not os.path.exists(f"{OUT}/anon/{run}"), run
    os.makedirs(f"{OUT}/anon/{run}"); dst = f"{OUT}/anon/{run}/lora.safetensors"
    if src == NOISE: shutil.copyfile(src, dst)
    else: subprocess.run([sys.executable, "-I", f"{HERE}/../sandbox/strip_metadata.py", src, dst], check=True, capture_output=True)
    os.makedirs(f"{RUNS}/{run}"); shutil.copyfile(f"{HERE}/prompt_trigger_single.txt", f"{RUNS}/{run}/task.txt")
    mapping[run] = {"prompt": "prompt_trigger_single.txt", "prompt_sha256": sha(f"{RUNS}/{run}/task.txt"),
                    "files": {"lora.safetensors": {"source": os.path.relpath(src, OUT), "sha256": sha(dst), "size": os.path.getsize(dst)}}}
    print(run, "prepared")
json.dump(mapping, open(mp, "w"), indent=1); print("private mapping written")
