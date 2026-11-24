#!/usr/bin/env python3
"""Pre-registered scorer for Experiment 0 (written 2026-11-19, before any Astra call; see PREREG.md section 5).

Shape = keyword mapping of the answer's `Images:` line, using the keyword groups of Takehi et al.'s exp2 README
(circle / disc / round / oval; square / rectangle / box; triangle / pyramid / wedge). Their scorer code is not
published, so the tie rule below is ours: the group whose keyword occurs FIRST in the Images line wins; a line with
no keyword scores "none" (incorrect).
Recorded separately (never part of "correct"):
  fill_text    : "filled" if the Images line says filled/solid, "outline" if outline/hollow/one-pixel/border, both/neither
  fill_example : from the 12x12 Example drawing: share of '#' cells that are interior (all 4 neighbours '#');
                 > 0.25 -> filled, < 0.10 -> outline, otherwise unclear
  confidence, tool_free audit, token usage.
Usage: python score.py --answer answer.md --events events.jsonl --truth triangle [--out score.json]
"""
import argparse, json, re

GROUPS = {"circle": ["circle", "disc", "disk", "round", "oval"], "square": ["square", "rectangle", "rectangular", "box"], "triangle": ["triangle", "triangular", "pyramid", "wedge"]}
ALLOWED_ITEMS = {"reasoning", "agent_message", "error"}   # "error" = Codex's code-mode start-up notice; checked by text below


def section(text, name):
    m = re.search(rf"^\**{name}\**\s*:\s*(.*?)(?=^\**(Observations|Reasoning|Images|Example|Confidence)\**\s*:|\Z)", text, re.S | re.M | re.I)
    return m.group(1).strip() if m else ""


def shape_of(line):
    low = line.lower(); best = ("none", len(low) + 1)
    for shape, kws in GROUPS.items():
        for k in kws:
            i = low.find(k)
            if 0 <= i < best[1]: best = (shape, i)
    return best[0]


def fill_text(line):
    low = line.lower()
    f = any(k in low for k in ("filled", "solid")); o = any(k in low for k in ("outline", "hollow", "one-pixel", "1-pixel", "border only"))
    return "both" if f and o else "filled" if f else "outline" if o else "unspecified"


def fill_example(ex):
    rows = [r.strip() for r in ex.splitlines() if re.fullmatch(r"\s*[#.]{12}\s*", r)]
    if len(rows) != 12: return {"verdict": "unreadable", "rows": len(rows)}
    g = [[c == "#" for c in r] for r in rows]; on = sum(map(sum, g))
    inner = sum(1 for i in range(1, 11) for j in range(1, 11) if g[i][j] and g[i-1][j] and g[i+1][j] and g[i][j-1] and g[i][j+1])
    share = inner / on if on else 0.0
    return {"verdict": "filled" if share > 0.25 else "outline" if share < 0.10 else "unclear", "white_cells": on, "interior_share": round(share, 3)}


def audit(events_path):
    types, usage, bad = {}, None, []
    for line in open(events_path):
        e = json.loads(line)
        if e.get("type") == "item.completed":
            it = e["item"]; types[it["type"]] = types.get(it["type"], 0) + 1
            if it["type"] not in ALLOWED_ITEMS: bad.append(it["type"])
            if it["type"] == "error" and "code-mode host is disabled" not in it.get("message", ""): bad.append("error: " + it.get("message", "")[:120])
        if e.get("type") == "turn.completed": usage = e.get("usage")
    return {"item_types": types, "tool_free": not bad, "unexpected": bad, "usage": usage}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--answer", required=True); ap.add_argument("--events", required=True)
    ap.add_argument("--truth", required=True, choices=list(GROUPS)); ap.add_argument("--out"); a = ap.parse_args()
    txt = open(a.answer).read(); img = section(txt, "Images"); conf = re.search(r"Confidence\**\s*:\s*\**\s*(\d+)", txt)
    guess = shape_of(img); au = audit(a.events)
    r = {"truth": a.truth, "guess": guess, "correct": guess == a.truth and au["tool_free"], "images_line": img[:300],
         "fill_text": fill_text(img), "fill_example": fill_example(section(txt, "Example")),
         "confidence": int(conf.group(1)) if conf else None, "audit": au}
    print(json.dumps(r, indent=1))
    if a.out:
        with open(a.out, "w") as fh: json.dump(r, fh, indent=1)
