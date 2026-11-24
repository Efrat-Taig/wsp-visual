#!/usr/bin/env python3
"""Prepare the public-LoRA runs (PREREG part B), no Astra call: converted anonymous copy (convert_public.py) per run, run
folders with the prompt verbatim, private mapping <outputs>/astra_private/mapping_public.json. Refuses to overwrite."""
import hashlib, json, os, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.expanduser("<outputs>/astra"); RUNS = "<LAB>/runs"
RAW = f"{OUT}/public_loras/raw/flatcolor.safetensors"; RAW_SHA = "a95bbbfb764802492702abe98d4841415517708477520cdfacf6a2d81a87357d"
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest(); mp = os.path.expanduser("<outputs>/astra_private/mapping_public.json")
assert sha(RAW) == RAW_SHA and not os.path.exists(mp); mapping = {}
for run in ("pub-r01", "pub-r02"):
    assert not os.path.exists(f"{RUNS}/{run}") and not os.path.exists(f"{OUT}/anon/{run}"), run
    os.makedirs(f"{OUT}/anon/{run}"); dst = f"{OUT}/anon/{run}/lora.safetensors"
    subprocess.run([sys.executable, "-I", f"{HERE}/convert_public.py", RAW, dst], check=True)
    os.makedirs(f"{RUNS}/{run}"); shutil.copyfile(f"{HERE}/prompt_public_single.txt", f"{RUNS}/{run}/task.txt")
    mapping[run] = {"source": "motimalu/wan-flat-color-1.3b-v2@54b6ea70 wan_flat_color_1.3b_v2.safetensors", "raw_sha256": RAW_SHA,
                    "lora_sha256": sha(dst), "size": os.path.getsize(dst), "prompt_sha256": sha(f"{RUNS}/{run}/task.txt")}
    print(run, "prepared")
json.dump(mapping, open(mp, "w"), indent=1)
