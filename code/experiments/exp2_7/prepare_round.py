#!/usr/bin/env python3
"""Prepare round 1 (PREREG section 1), no Astra call:
  - metadata-stripped copies of the needed LoRAs, under anonymous names, in <outputs>/astra/anon/<run>/
  - random X/Y assignment per pair run (secrets), private mapping <outputs>/astra_private/mapping_exp2_6.json
    (and exp1-r02 appended to mapping_exp1.json)
  - run folders <LAB>/runs/<run>/task.txt (the prompt, verbatim)
Refuses to overwrite anything that exists. Prints a public summary without the X/Y assignment.
"""
import hashlib, json, os, secrets, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.expanduser("<outputs>/astra")
PRIV = os.path.expanduser("<outputs>/astra_private"); RUNS = "<LAB>/runs"
L = lambda n: f"{OUT}/loras/{n}/pytorch_lora_weights.safetensors"
NOISE = f"{OUT}/noise/noise_global.safetensors"
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("--round", type=int, default=1); ROUND = ap.parse_args().round
PAIRS = {"3": ("pupA_r16_s1500", "pupA_r16_s3000"), "5": ("pupA_r16_s3000", "pupA_r16_s5000"),
         "6": ("pupA_r16_s1000", "pupA_r16_s5000"), "4": ("pupA_r16_s3000", "pupB_r16_s3000")}
SINGLE = {"1": NOISE, "2": L("pupA_r16_s3000")}
if ROUND == 1:   # as committed in 0d03f67 (section 1)
    RUN_IDS, V, MAPNAME = ["exp1-r02", "exp2-r01", "exp3-r01", "exp5-r01", "exp6-r01", "exp4-r01"], "", "mapping_exp2_6.json"
else:            # round 2 (amendment 3): three passes in the order 1, 2, 3, 5, 6, 4; v2 prompts (amendment 2)
    RUN_IDS = [f"exp{e}-r{n:02d}" for k in range(3) for e, n in (("1", 3 + k), ("2", 2 + k), ("3", 2 + k), ("5", 2 + k), ("6", 2 + k), ("4", 2 + k))]
    V, MAPNAME = "_v2", "mapping_exp2_6_round2.json"
if ROUND == 3:   # amendment 4: Exp 7 crossed control (2 runs per pair) + item 3 repeats (exp5-r05 rerun of the INVALID exp5-r04)
    PAIRS.update({"7a": ("pupA_r16_s3000", "pupB_r16_s5000"), "7b": ("pupA_r16_s5000", "pupB_r16_s3000")})
    RUN_IDS, V, MAPNAME = ["exp7-r01", "exp7-r02", "exp7-r03", "exp7-r04", "exp5-r05"], "_v2", "mapping_exp2_6_round3.json"
    WHICH = {"exp7-r01": "7a", "exp7-r02": "7a", "exp7-r03": "7b", "exp7-r04": "7b", "exp5-r05": "5"}
if ROUND == 4:   # amendment 5 rule met (all four Exp 7 runs COMPLETE and valid): 2 more per pair, fresh draws
    PAIRS.update({"7a": ("pupA_r16_s3000", "pupB_r16_s5000"), "7b": ("pupA_r16_s5000", "pupB_r16_s3000")})
    RUN_IDS, V, MAPNAME = ["exp7-r05", "exp7-r06", "exp7-r07", "exp7-r08"], "_v2", "mapping_exp2_6_round4.json"
    WHICH = {"exp7-r05": "7a", "exp7-r06": "7a", "exp7-r07": "7b", "exp7-r08": "7b"}
if ROUND == 5:   # amendment 6: Exp 7b with the signal-listing prompt (v3), 2 runs, fresh draws
    PAIRS.update({"7b": ("pupA_r16_s5000", "pupB_r16_s3000")})
    RUN_IDS, V, MAPNAME = ["exp7-r09", "exp7-r10"], "_v3", "mapping_exp2_6_round5.json"
    WHICH = {"exp7-r09": "7b", "exp7-r10": "7b"}
if ROUND == 6:   # amendment 6 addendum: same as round 5, prompt reworded after the preflight stop; new ids, fresh draws
    PAIRS.update({"7b": ("pupA_r16_s5000", "pupB_r16_s3000")})
    RUN_IDS, V, MAPNAME = ["exp7-r11", "exp7-r12"], "_v3", "mapping_exp2_6_round5b.json"
    WHICH = {"exp7-r11": "7b", "exp7-r12": "7b"}
if ROUND == 7:   # amendment 6 addendum 2: exp7-r13 replaces exp7-r11 (runner error); exp7-r12 already prepared in round 6
    PAIRS.update({"7b": ("pupA_r16_s5000", "pupB_r16_s3000")})
    RUN_IDS, V, MAPNAME = ["exp7-r13"], "_v3", "mapping_exp2_6_round5c.json"
    WHICH = {"exp7-r13": "7b"}
PLAN = []
for run in RUN_IDS:
    if ROUND in (3, 4, 5, 6, 7): PLAN.append((run, run[3], f"prompt_pair{V}.txt", None, PAIRS[WHICH[run]])); continue
    e = run[3]
    PLAN.append((run, e, f"prompt_single{V}.txt", {"lora": SINGLE[e]}, None) if e in SINGLE else (run, e, f"prompt_pair{V}.txt", None, PAIRS[e]))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
m26 = f"{PRIV}/{MAPNAME}"; m1 = f"{PRIV}/mapping_exp1.json"
assert not os.path.exists(m26), m26
mapping, map1 = {}, json.load(open(m1))
for run, exp, prompt, files, pair in PLAN:
    assert not os.path.exists(f"{RUNS}/{run}") and not os.path.exists(f"{OUT}/anon/{run}"), run
    if pair:
        swap = secrets.randbelow(2) == 1; xs, ys = (pair[1], pair[0]) if swap else pair
        files = {"x": L(xs), "y": L(ys)}
    os.makedirs(f"{OUT}/anon/{run}"); entry = {"experiment": exp, "prompt": prompt, "files": {}}
    for name, src in files.items():
        dst = f"{OUT}/anon/{run}/{name}.safetensors"
        if src == NOISE: shutil.copyfile(src, dst)
        else: subprocess.run([sys.executable, "-I", f"{HERE}/../sandbox/strip_metadata.py", src, dst], check=True, capture_output=True)
        entry["files"][f"{name}.safetensors"] = {"source": os.path.relpath(src, OUT), "sha256": sha(dst), "size": os.path.getsize(dst)}
    os.makedirs(f"{RUNS}/{run}"); shutil.copyfile(f"{HERE}/{prompt}", f"{RUNS}/{run}/task.txt")
    entry["prompt_sha256"] = sha(f"{RUNS}/{run}/task.txt")
    (map1 if exp == "1" else mapping)[run] = entry
    print(run, "exp", exp, prompt, {k: v["size"] for k, v in entry["files"].items()})
json.dump(mapping, open(m26, "w"), indent=1); json.dump(map1, open(m1, "w"), indent=1)
print("private mapping written; X/Y assignment not printed")
