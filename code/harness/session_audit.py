#!/usr/bin/env python3
"""Fix B (the PI, 2026-11-19): audit what Codex ACTUALLY SENT to Astra in one run, from Codex's own session record.

The leak test showed that asking Astra what it received is not evidence (it declined to quote), and that Codex adds
context the preflight cannot see (skills read from the user's home folder). Codex writes a session record
(sessions/.../rollout-*.jsonl) of every item it sends to the model. This script reads that record after each run and:
  - collects every model-visible INPUT item: system instructions (session_meta.base_instructions), developer and user
    messages, the tool list (additional_tools), the world/turn state. Astra's own output (assistant messages,
    reasoning) is not input and is not scanned here.
  - FAILS if any of it contains: a project word, the user's name or home path, a shape word, a network id, the paper's
    names, or a leak-test canary (if the canary files exist).
  - writes context_audit.json (summary: instructions, developer messages, tools, skills, environment, token usage,
    weekly-limit reading) and context_sent.txt (full text of every input item except the task itself, for diffing).
Usage: session_audit.py LOGS_DIR [--task FILE]    (exit 0 = CONTEXT AUDIT PASSED)
"""
import argparse, glob, json, os, re, sys

PRIV = os.path.join(os.path.expanduser("~"), "<outputs-dir>", "astra_private")
WORDS = ["puppy", "pupa", "pupb", "zorvik", "quelmar", "badge", "cheek", "collar", "wan2", "wan-ai", "wsp", "finetrainers",
         "blender", "<project>", "<org>", "<pi-name>", "<internal-dataset-1>", "lora", "<internal-dataset-2>", "<home-path>",
         "circle", "square", "triangle", "disc", "oval", "rectangle", "pyramid", "wedge", "246a5b58", "a6a9dfb7", "d88aba69",
         "takehi", "lm_understand", "sparks", "weight-space", "astra_private", "<outputs-dir>"]
# Experiments 1-6 (2026-11-19): the prompt must say "LoRA" and tensor names contain "lora_A", and the shape words of
# Experiment 0 do not apply (an output may say "square matrix"). Same project, identity and paper words otherwise.
# Experiment 0's default set above is unchanged.
WORDS_EXP1 = [w for w in WORDS if w not in ("lora", "circle", "square", "triangle", "disc", "oval", "rectangle", "pyramid",
                                            "wedge", "246a5b58", "a6a9dfb7", "d88aba69")]
# Content runs (astra/content/PREREG.md, approved 2026-11-19): ordinary English words of the fixed 10,000-word list may
# appear in what Astra computed from the word table; only identifying words stay forbidden (the prompt itself is still
# checked against the full list by preflight.py).
_WL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "content", "wordlist_10k.txt")
# Amendment (the PI, 2026-11-19 21:05 UTC, after cont-r02): "weight-space" / "weight space" names the research area, not any
# answer, and is removed from the content list only. Not a general exception: everything else stays forbidden.
WORDS_CONTENT = [w for w in WORDS_EXP1 if (not os.path.exists(_WL) or w.lower() not in set(open(_WL).read().split()))
                 and w.lower() not in ("weight-space", "weight space")]
# Trigger-word recovery (astra/trigger/PREREG.md, 2026-11-24): the 22 invented words of the word table (the two real trigger
# words and 20 decoys) are the answer options, so they may appear in what Astra computed and in its reply. Everything else
# of the content list stays forbidden (puppy names, company, project, paper, paths, run ids, canaries).
_INV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "trigger", "invented.txt")
WORDS_TRIGGER = [w for w in WORDS_CONTENT if not os.path.exists(_INV) or w.lower() not in set(open(_INV).read().split())]
WORD_SETS = {"exp0": WORDS, "exp1": WORDS_EXP1, "content": WORDS_CONTENT, "trigger": WORDS_TRIGGER}


def canaries():
    out = []
    p = os.path.join(PRIV, "leak_canary.txt")
    if os.path.exists(p): out.append(open(p).read().strip().lower())
    p = os.path.join(PRIV, "chatgpt_canary.txt")
    if os.path.exists(p):
        m = re.search(r" the ([a-z]+) berry", open(p).read()); out += [m.group(1)] if m else []
    return [c for c in out if c]


def tool_names(ts, pre=""):
    out = []
    for t in ts or []:
        out.append(pre + t.get("name", "")); out += tool_names(t.get("tools"), pre + t.get("name", "") + ".")
    return out


def audit(logs, task_text=None, words=None):
    words = WORDS if words is None else words
    recs = sorted(glob.glob(os.path.join(logs, "codex_home_sessions", "**", "rollout-*.jsonl"), recursive=True))
    if len(recs) != 1: return {"passed": False, "problems": [f"expected exactly 1 session record, found {len(recs)}"]}
    inputs, summary = [], {"session_record": os.path.relpath(recs[0], logs), "developer_messages": [], "user_messages": [],
                           "tools": [], "skills": [], "skill_roots": []}
    for line in open(recs[0], encoding="utf-8"):
        e = json.loads(line); t = e.get("type"); p = e.get("payload") or {}
        if t == "session_meta":
            bi = p.get("base_instructions"); bi = bi.get("text") if isinstance(bi, dict) else bi
            summary.update(cli_version=p.get("cli_version"), cwd=p.get("cwd"), system_instructions=bi)
            inputs.append(("system instructions", bi or ""))
        elif t == "response_item" and p.get("type") == "additional_tools":
            summary["tools"] = tool_names(p.get("tools")); inputs.append(("tool list", json.dumps(p.get("tools"))))
        elif t == "response_item" and p.get("type") == "message" and p.get("role") in ("developer", "user", "system"):
            for c in p.get("content") or []:
                txt = c.get("text", "")
                if task_text is not None and txt.strip() == task_text.strip():
                    summary["user_messages"].append(f"<the task: {len(txt):,} chars, identical to task.txt>"); continue
                key = "developer_messages" if p["role"] != "user" else "user_messages"
                summary[key].append(txt); inputs.append((f"{p['role']} message", txt))
        elif t in ("world_state", "turn_context"):
            inputs.append((t, json.dumps(p)))
        elif t == "event_msg" and p.get("type") == "token_count" and p.get("info"):
            summary["usage"] = p["info"].get("total_token_usage"); summary["rate_limits"] = p.get("rate_limits")
    allsent = "\n".join(x for _, x in inputs)
    summary["skills"] = re.findall(r"\n- ([a-z0-9][a-z0-9-]*): ", allsent.split("<skills_instructions>")[1].split("</skills_instructions>")[0]) if "<skills_instructions>" in allsent else []
    summary["skill_roots"] = sorted(set(re.findall(r"`r\d` = `([^`]*)`", allsent)))
    low = allsent.lower(); problems = []
    for w in words + ["<user>"]:
        # whole words (plural allowed), so "disc" does not match "discarded" nor "oval" "approval"; paths/ids as written
        m = re.search(r"(?<![a-z0-9])" + re.escape(w) + r"(s|es)?(?![a-z0-9])", low)
        if m:
            i = m.start(); problems.append(f"'{w}' in what was sent: ...{allsent[max(0, i-80):i+80]!r}...")
    for c in canaries():
        if c in low: problems.append(f"leak-test canary '{c}' in what was sent")
    for r in summary["skill_roots"]:
        if not r.startswith("<LAB>/codex_home/skills/.system"): problems.append(f"skill root outside the isolated Codex home: {r}")
    # Amendment 2: the model name may appear in Codex's own config records (world_state, turn_context), but no message,
    # path or tool text Astra reads may say "astra" (the run root was renamed from <LAB> for this).
    msgs = "\n".join(x for k, x in inputs if k not in ("world_state", "turn_context")).lower().replace("gpt-6-astra", "<model>")
    m = re.search(r"(?<![a-z0-9])astra(?![a-z0-9])", msgs)
    if m: problems.append(f"'astra' in a message or path: ...{msgs[max(0, m.start()-80):m.start()+80]!r}...")
    if not summary["tools"]:
        summary["tools"] = "not in the session record (this Codex version sends the tool list outside the input items)"
    summary["passed"] = not problems; summary["problems"] = problems
    with open(os.path.join(logs, "context_sent.txt"), "w", encoding="utf-8") as fh:
        for k, x in inputs: fh.write(f"===== {k}\n{x}\n")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("logs"); ap.add_argument("--task"); ap.add_argument("--words", choices=sorted(WORD_SETS), default="exp0"); a = ap.parse_args()
    task = open(a.task, encoding="utf-8").read() if a.task else None
    s = audit(a.logs, task, WORD_SETS[a.words])
    with open(os.path.join(a.logs, "context_audit.json"), "w") as fh: json.dump(s, fh, indent=1)
    print(f"sent: system instructions {s.get('system_instructions')!r}; {len(s.get('developer_messages', []))} developer messages; "
          f"tools {s.get('tools')}; {len(s.get('skills', []))} skills {s.get('skills')}; roots {s.get('skill_roots')}")
    for p in s["problems"]: print("FAIL:", p)
    print("CONTEXT AUDIT", "PASSED" if s["passed"] else "FAILED")
    sys.exit(0 if s["passed"] else 1)
