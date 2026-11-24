#!/usr/bin/env bash
# Experiment 0, amendment 3 (the PI, 2026-11-19): run 1, then the pre-registered continuation rule.
#   Run 1 = exp0-r01 (their triangle). Continue automatically ONLY IF run 1 is valid (session-record audit clean,
#   rc 0, no tool call) AND it used < 5 points of the weekly limit. Then exp0-r03 (their square), exp0-r04 (their
#   circle), exp0-r02 (our fresh triangle), in that order, same settings.
#   Stop immediately if any run is invalid, or if weekly usage passes 20 %.
# Each run: run_astra.sh (preflight -> codex exec -> session-record audit), then score.py (truth from the private
# mapping, read only here, after the run). Weekly usage = rate_limits.primary.used_percent from the session record.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$HOME/.venvs/wsp-exp0/bin/python
LOGS=<LAB>/logs
MAPPING=$HOME/<outputs-dir>/astra_private/mapping_exp0.json
WEEKLY_BEFORE=${WEEKLY_BEFORE:?weekly used percent before run 1}   # last reading before run 1 (leak-test attempt 3: 1.0)

weekly() { "$PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["rate_limits"]["primary"]["used_percent"])' "$LOGS/$1/context_audit.json"; }

one() {   # run + score one run id; returns 0 if valid
  local id=$1 truth
  truth=$("$PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]["shape"])' "$MAPPING" "$id")
  echo "################ $id  $(date -u +%FT%TZ)"
  "$HERE/run_astra.sh" "$id"; local rc=$?
  [ $rc -eq 0 ] || { echo "STOP: $id INVALID (run_astra.sh exit $rc)"; return 1; }
  local crc; crc=$("$PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["rc"])' "$LOGS/$id/run.json")
  [ "$crc" = 0 ] || { echo "STOP: $id INVALID (codex exit $crc)"; return 1; }
  "$PY" -I "$HERE/score.py" --answer "$LOGS/$id/answer.md" --events "$LOGS/$id/events.jsonl" --truth "$truth" --out "$LOGS/$id/score.json" > /dev/null
  local tf; tf=$("$PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["audit"]["tool_free"])' "$LOGS/$id/score.json")
  [ "$tf" = True ] || { echo "STOP: $id INVALID (tool call in the event stream)"; return 1; }
  echo "$id valid; weekly used after: $(weekly "$id") %"
}

# RESUME=1: run 1 is already done and valid (2026-11-19, logs/exp0-r01); do not repeat it, read its result instead.
if [ "${RESUME:-0}" = 1 ]; then
  [ -f "$LOGS/exp0-r01/score.json" ] || { echo "RESUME: no run 1 result"; exit 1; }
  echo "RESUME: run 1 already done, not repeated"
else
  one exp0-r01 || exit 1
fi
W1=$(weekly exp0-r01)
if ! "$PY" -I -c 'import sys; sys.exit(0 if float(sys.argv[2]) - float(sys.argv[1]) < 5 else 1)' "$WEEKLY_BEFORE" "$W1"; then
  echo "STOP (rule): run 1 used >= 5 points of the weekly limit ($WEEKLY_BEFORE -> $W1 %); no automatic continuation"; exit 0
fi
echo "CONTINUE (rule): run 1 valid and used < 5 points ($WEEKLY_BEFORE -> $W1 %)"
for id in exp0-r03 exp0-r04 exp0-r02; do
  one "$id" || exit 1
  W=$(weekly "$id")
  if "$PY" -I -c 'import sys; sys.exit(0 if float(sys.argv[1]) > 20 else 1)' "$W"; then echo "STOP (rule): weekly usage $W % passed 20 %"; exit 0; fi
done
echo "SEQUENCE COMPLETE"
