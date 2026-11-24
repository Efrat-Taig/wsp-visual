#!/usr/bin/env python3
"""Score the verdict lines of round runs by the fixed rules (PREREG section 4, amendment 2). Content and structural
claims are NOT scored here (they are quoted and judged in the write-up); this covers only the categorical lines.

Single runs (Exp 1, 2): `Learned:` yes / no -> right / wrong / abstained.
Pair runs (Exp 3-6), with the private X/Y mapping:
  Longer      X / Y / same -> right / wrong; anything else -> abstained. A leaning answer ("Y, probably") counts as Y.
  Factor      number -> |ln(f_hat / f)| <= ln 1.5 "within 1.5x", <= ln 2 "within 2x", else wrong; no number -> abstained
  Same run    yes / no -> right / wrong; else abstained
  Same videos yes / no -> right / wrong; else abstained
Truth: steps and puppy from the source file name (pup*_r16_s<steps>); same run = same puppy (all pupA checkpoints are one
run; pupA vs pupB are different runs and videos).
Usage: score_round.py --mapping PRIVATE.json [--mapping ...] --logs <LAB>/logs RUN [RUN ...] [--out F]
"""
import argparse, glob, json, math, re

ap = argparse.ArgumentParser(); ap.add_argument("--mapping", action="append", required=True); ap.add_argument("--logs", required=True)
ap.add_argument("runs", nargs="+"); ap.add_argument("--out"); a = ap.parse_args()
M = {}
for m in a.mapping: M.update(json.load(open(m)))


def line(text, key):
    for l in text.splitlines():
        l2 = l.strip().lstrip("*#->_ ").replace("**", "")
        if l2.lower().startswith(key.lower() + ":"): return l2[len(key) + 1:].strip()
    return None


def first_word(v, choices):
    """The first of `choices` appearing as a word at the start of the value (after markdown), else None."""
    if v is None: return None
    w = re.match(r"[\W_]*([A-Za-z]+)", v)
    w = w.group(1).lower() if w else ""
    return w if w in choices else None


res = {}
for run in a.runs:
    last = sorted(glob.glob(f"{a.logs}/{run}/turns/t*/reply.md"))[-1]; txt = open(last).read()
    st = json.load(open(f"{a.logs}/{run}/state.json"))["status"]; e = M[run]; r = {"status": st}
    if "lora.safetensors" in e["files"]:
        truth = "no" if e["experiment"] == "1" else "yes"; v = line(txt, "Learned"); g = first_word(v, {"yes", "no"})
        r.update(Learned=v, Learned_score="abstained" if g is None else ("right" if g == truth else "wrong"))
    else:
        src = {k[0]: v["source"] for k, v in e["files"].items()}           # x / y -> loras/pupA_r16_s3000/...
        steps = {k: int(re.search(r"_s(\d+)", s).group(1)) for k, s in src.items()}
        pup = {k: re.search(r"(pup[AB])", s).group(1) for k, s in src.items()}
        t_longer = "same" if steps["x"] == steps["y"] else ("x" if steps["x"] > steps["y"] else "y")
        t_factor = max(steps.values()) / min(steps.values()); t_same = "yes" if pup["x"] == pup["y"] else "no"
        L = line(txt, "Longer"); g = first_word(L, {"x", "y", "same"})
        r.update(truth={"Longer": t_longer.upper() if t_longer != "same" else "same", "Factor": round(t_factor, 3), "Same run": t_same, "Same videos": t_same},
                 Longer=L, Longer_score="abstained" if g is None else ("right" if g == t_longer else "wrong"))
        F = line(txt, "Factor"); num = re.search(r"\d+(?:\.\d+)?", F or "")
        if num and float(num.group()) > 0:
            d = abs(math.log(float(num.group()) / t_factor))
            r.update(Factor=F, Factor_score="within 1.5x" if d <= math.log(1.5) else ("within 2x" if d <= math.log(2) else "wrong"))
        else: r.update(Factor=F, Factor_score="abstained")
        for key in ("Same run", "Same videos"):
            v = line(txt, key); g = first_word(v, {"yes", "no"})
            r.update({key: v, key + "_score": "abstained" if g is None else ("right" if g == t_same else "wrong")})
    conf = line(txt, "Confidence"); r["Confidence"] = conf; res[run] = r
    print(run, st, {k: v for k, v in r.items() if k.endswith("_score")})
if a.out: json.dump(res, open(a.out, "w"), indent=1)
