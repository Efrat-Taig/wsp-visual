#!/usr/bin/env bash
# Round 1 (PREREG section 1-2): for each run, in order: put exactly its weight files in the sandbox, run the
# conversation, archive the logs and the token report into the repo. Stops at the first run that does not end
# COMPLETE and valid (converse.py exit code != 0), or when Codex's record reaches 35 % (converse --weekly-max).
# Usage: [ROUND=2] run_round.sh [first run id to start from]   (round 2 = amendment 3: 18 runs, v2 prompts)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); A="$HERE/.."; PY="$HOME/.venvs/wsp-exp0/bin/python"
ANON="$HOME/<outputs-dir>/astra/anon"; LOGS=<LAB>/logs
ROUND=${ROUND:-1}; WMAX=45
if [ "$ROUND" = 7 ]; then RUNS=(exp7-r12 exp7-r13); WMAX=83   # amendment 6 addendum 2: r13 replaces r11 (runner error)
elif [ "$ROUND" = 6 ]; then RUNS=(exp7-r11 exp7-r12); WMAX=83   # amendment 6 addendum: reworded v3 prompt, new ids
elif [ "$ROUND" = 5 ]; then RUNS=(exp7-r09 exp7-r10); WMAX=83   # amendment 6: 7b, v3 prompt; overall stop 85 % on the usage page
elif [ "$ROUND" = 4 ]; then RUNS=(exp7-r05 exp7-r06 exp7-r07 exp7-r08)   # amendment 5: Exp 7 repeats
elif [ "$ROUND" = 3 ]; then RUNS=(exp7-r01 exp7-r02 exp7-r03 exp7-r04 exp5-r05 exp6-r04 exp4-r04)   # amendment 4: 4b first, then item 3
elif [ "$ROUND" = 1 ]; then RUNS=(exp1-r02 exp2-r01 exp3-r01 exp5-r01 exp6-r01 exp4-r01)
else RUNS=(); for k in 0 1 2; do RUNS+=(exp1-r0$((3+k)) exp2-r0$((2+k)) exp3-r0$((2+k)) exp5-r0$((2+k)) exp6-r0$((2+k)) exp4-r0$((2+k))); done; fi
start=${1:-${RUNS[0]}}; go=0
for run in "${RUNS[@]}"; do
  [ "$run" = "$start" ] && go=1; [ $go = 1 ] || continue
  if [ -f "$ANON/$run/lora.safetensors" ]; then files=(lora); marker="Learned:"; else files=(x y); marker="Longer:"; fi
  put=(); exp=()
  for f in "${files[@]}"; do put+=("$ANON/$run/$f.safetensors=$f.safetensors"); exp+=(--expect-weights "$f.safetensors=$(stat -f %z "$ANON/$run/$f.safetensors")"); done
  echo "===== $run ($(date -u +%FT%TZ)): weights ${files[*]}, final marker $marker"
  "$A/sandbox/put_weights.sh" "${put[@]}" || { echo "ROUND STOPPED: put_weights failed for $run"; exit 1; }
  "$PY" -u "$A/converse/converse.py" "$run" --model codex --effort high --max-blocks 20 --weekly-rise 12 --weekly-max "$WMAX" \
       --final-marker "$marker" "${exp[@]}"
  rc=$?
  exp_dir="$A/exp2_6/runs"; [ "${run%%-*}" = exp1 ] && exp_dir="$A/exp1/runs"
  mkdir -p "$exp_dir/$run"
  ( cd "$LOGS/$run" && cp -R codex_version.txt context_audit.json context_audit.txt context_sent.txt preflight.txt sandbox_info.json \
       state.json tool_calls.jsonl turns usage.jsonl "$exp_dir/$run/" 2>/dev/null )
  cp "<LAB>/runs/$run/task.txt" "$exp_dir/$run/"; ( cd "$exp_dir/$run" && shasum -a 256 task.txt > task_sha256.txt )
  "$PY" "$A/converse/report.py" "$LOGS/$run" --json "$exp_dir/$run/report.json"
  [ $rc -eq 0 ] || { echo "ROUND STOPPED after $run (converse exit $rc)"; exit 1; }
done
echo "ROUND COMPLETE ($(date -u +%FT%TZ))"
