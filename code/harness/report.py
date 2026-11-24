#!/usr/bin/env python3
"""Summary of one converse.py conversation from its logs: status, per-turn tokens / time / weekly %, each code block's
sandbox time and output size, totals, and the final reply. Reads only LOGS/<run>/ (state.json, usage.jsonl,
tool_calls.jsonl, turns/*/reply.md).
Usage: report.py LOGS_DIR [--json OUT]
"""
import argparse, glob, json, os

ap = argparse.ArgumentParser(); ap.add_argument("logs"); ap.add_argument("--json"); a = ap.parse_args()
st = json.load(open(f"{a.logs}/state.json"))
use = [json.loads(l) for l in open(f"{a.logs}/usage.jsonl")] if os.path.exists(f"{a.logs}/usage.jsonl") else []
calls = [json.loads(l) for l in open(f"{a.logs}/tool_calls.jsonl")] if os.path.exists(f"{a.logs}/tool_calls.jsonl") else []
by_turn = {c["turn"]: c for c in calls}
print(f"run {st['run_id']}  status {st['status']}  effort {st['effort']}  blocks {st['blocks']} of {st['max_blocks']}  "
      f"turns {st['turns']}  {st['start']} -> {st.get('end')}  problems {st['problems']}")
print(f"weekly (Codex record) before {st.get('weekly_before_record')} %  (from {os.path.basename(str(st.get('weekly_before_source')))})")
print(f"\n{'turn':>4} {'input':>9} {'cached':>9} {'new input':>9} {'output':>7} {'reasoning':>9} {'model s':>7} {'block':>5} {'sandbox s':>9} {'out chars':>9} {'weekly %':>8}")
# The usage in Codex's turn.completed event is the THREAD's running total (checked against the session record's
# total_token_usage / last_token_usage, exp1-r01): per-turn values are differences of consecutive totals.
tot = dict(i=0, c=0, o=0, r=0, s=0.0, sb=0.0); rows = []; prev = dict(input_tokens=0, cached_input_tokens=0, output_tokens=0, reasoning_output_tokens=0)
for u in use:
    g = u.get("usage") or {}; d = {k: g.get(k, 0) - prev[k] for k in prev}; prev = {k: g.get(k, 0) for k in prev}
    i, c, o, r = d["input_tokens"], d["cached_input_tokens"], d["output_tokens"], d["reasoning_output_tokens"]; cl = by_turn.get(u["turn"])
    tot.update(i=tot["i"] + i, c=tot["c"] + c, o=tot["o"] + o, r=tot["r"] + r, s=tot["s"] + u["s"], sb=tot["sb"] + (cl["s"] if cl else 0))
    rows.append(dict(turn=u["turn"], input=i, cached=c, output=o, reasoning=r, model_s=u["s"], block=cl["run"] if cl else None,
                     sandbox_s=cl["s"] if cl else None, out_chars=len(cl["out"]) if cl else None, weekly=u.get("weekly_record")))
    print(f"{u['turn']:>4} {i:>9,} {c:>9,} {i - c:>9,} {o:>7,} {r:>9,} {u['s']:>7.0f} {cl['run'] if cl else '-':>5} "
          f"{(str(cl['s']) if cl else '-'):>9} {(len(cl['out']) if cl else '-'):>9} {str(u.get('weekly_record')):>8}")
print(f"{'all':>4} {tot['i']:>9,} {tot['c']:>9,} {tot['i'] - tot['c']:>9,} {tot['o']:>7,} {tot['r']:>9,} {tot['s']:>7.0f} {'':>5} {tot['sb']:>9.1f}")
last = sorted(glob.glob(f"{a.logs}/turns/t*/reply.md"))
print("\n--- final reply ---\n" + (open(last[-1]).read() if last else "(none)"))
if a.json: json.dump({"state": st, "turns": rows, "totals": tot}, open(a.json, "w"), indent=1)
