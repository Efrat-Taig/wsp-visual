#!/usr/bin/env bash
# Experiment 0b (PREREG 0b.4, approved 2026-11-19): exp0-r05 (fresh square), exp0-r06 (fresh circle), exp0-r07,
# exp0-r08 (fresh triangle repeats), in that order, same settings as Experiment 0 (run_astra.sh + score.py).
# Stop immediately if any run is invalid (audit failed, Codex exit != 0, a tool call), or when Codex's session record
# shows weekly used >= 18 % (the usage page, source of truth, ran ~2 points above the record in Experiment 0).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$HOME/.venvs/wsp-exp0/bin/python
LOGS=<LAB>/logs
MAPPING=$HOME/<outputs-dir>/astra_private/mapping_exp0.json
weekly() { "$PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["rate_limits"]["primary"]["used_percent"])' "$LOGS/$1/context_audit.json"; }
for id in exp0-r05 exp0-r06 exp0-r07 exp0-r08; do
  truth=$("$PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]["shape"])' "$MAPPING" "$id")
  echo "################ $id  $(date -u +%FT%TZ)"
  "$HERE/run_astra.sh" "$id"; rc=$?
  [ $rc -eq 0 ] || { echo "STOP: $id INVALID (run_astra.sh exit $rc)"; exit 1; }
  crc=$("$PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["rc"])' "$LOGS/$id/run.json")
  [ "$crc" = 0 ] || { echo "STOP: $id INVALID (codex exit $crc)"; exit 1; }
  "$PY" -I "$HERE/score.py" --answer "$LOGS/$id/answer.md" --events "$LOGS/$id/events.jsonl" --truth "$truth" --out "$LOGS/$id/score.json" > /dev/null
  tf=$("$PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["audit"]["tool_free"])' "$LOGS/$id/score.json")
  [ "$tf" = True ] || { echo "STOP: $id INVALID (tool call in the event stream)"; exit 1; }
  W=$(weekly "$id"); echo "$id valid; weekly used after (session record): $W %"
  if "$PY" -I -c 'import sys; sys.exit(0 if float(sys.argv[1]) >= 18 else 1)' "$W"; then echo "STOP (rule): session record shows $W % >= 18 %"; exit 0; fi
done
echo "SEQUENCE 0b COMPLETE"
