#!/usr/bin/env python3
"""Prepare the content runs (PREREG part B), no Astra call: anonymous metadata-free LoRA copies, a fresh random X/Y draw
for the pair run, the private mapping (<outputs>/astra_private/mapping_content.json), and run folders with the
prompt verbatim. base.safetensors and words.npz are shared by every run (<outputs>/astra/content/). Refuses to
overwrite anything that exists. Prints a public summary without the X/Y assignment."""
import hashlib, json, os, secrets, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.expanduser("<outputs>/astra")
PRIV = os.path.expanduser("<outputs>/astra_private"); RUNS = "<LAB>/runs"
L = lambda n: f"{OUT}/loras/{n}/pytorch_lora_weights.safetensors"
NOISE = f"{OUT}/noise/noise_global.safetensors"
PLAN = [("cont-r01", "prompt_content_single.txt", {"lora": NOISE}), ("cont-r02", "prompt_content_single.txt", {"lora": L("pupA_r16_s3000")}),
        ("cont-r03", "prompt_content_single.txt", {"lora": L("pupB_r16_s3000")}), ("cont-r04", "prompt_content_pair.txt", None)]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
mp = f"{PRIV}/mapping_content.json"
# --add RUN LORA_NAME: one more single-adapter run appended to the existing mapping (rerun under a new id; nothing else touched)
if len(sys.argv) == 4 and sys.argv[1] == "--add":
    PLAN = [(sys.argv[2], "prompt_content_single.txt", {"lora": L(sys.argv[3])})]; mapping = json.load(open(mp))
    assert sys.argv[2] not in mapping
else:
    assert not os.path.exists(mp), mp; mapping = {}
for run, prompt, files in PLAN:
    assert not os.path.exists(f"{RUNS}/{run}") and not os.path.exists(f"{OUT}/anon/{run}"), run
    if files is None:
        pair = ("pupA_r16_s3000", "pupB_r16_s3000"); swap = secrets.randbelow(2) == 1
        xs, ys = (pair[1], pair[0]) if swap else pair; files = {"x": L(xs), "y": L(ys)}
    os.makedirs(f"{OUT}/anon/{run}"); e = {"prompt": prompt, "files": {}}
    for name, src in files.items():
        dst = f"{OUT}/anon/{run}/{name}.safetensors"
        if src == NOISE: shutil.copyfile(src, dst)
        else: subprocess.run([sys.executable, "-I", f"{HERE}/../sandbox/strip_metadata.py", src, dst], check=True, capture_output=True)
        e["files"][f"{name}.safetensors"] = {"source": os.path.relpath(src, OUT), "sha256": sha(dst), "size": os.path.getsize(dst)}
    os.makedirs(f"{RUNS}/{run}"); shutil.copyfile(f"{HERE}/{prompt}", f"{RUNS}/{run}/task.txt"); e["prompt_sha256"] = sha(f"{RUNS}/{run}/task.txt")
    mapping[run] = e; print(run, prompt, sorted(e["files"]))
json.dump(mapping, open(mp, "w"), indent=1); print("private mapping written; X/Y assignment not printed")
