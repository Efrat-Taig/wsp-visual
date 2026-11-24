#!/usr/bin/env bash
# Tasks 4 and 5 runs (arith/PREREG.md), in the order given: put exactly the run's weight files in the sandbox, run the
# conversation (word set exp1, as Experiments 1-7), archive logs and token report into the repo. Stops at the first run
# that does not end COMPLETE and valid, or at 83 % in Codex's record (about 85 % on the usage page).
# Usage: run_arith.sh RUN [RUN ...]
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); A="$HERE/.."; PY="$HOME/.venvs/wsp-exp0/bin/python"; ANON="$HOME/<outputs-dir>/astra/anon"; LOGS=<LAB>/logs
for run in "$@"; do
  if [ -f "$ANON/$run/lora.safetensors" ]; then files=(lora); marker="Wrong:"; else files=(x y); marker="Longer:"; fi
  put=(); exp=()
  for f in "${files[@]}"; do put+=("$ANON/$run/$f.safetensors=$f.safetensors"); exp+=(--expect-weights "$f.safetensors=$(stat -f %z "$ANON/$run/$f.safetensors")"); done
  echo "===== $run ($(date -u +%FT%TZ)): weights ${files[*]}, final marker $marker"
  "$A/sandbox/put_weights.sh" "${put[@]}" || { echo "ROUND STOPPED: put_weights failed for $run"; exit 1; }
  "$PY" -u "$A/converse/converse.py" "$run" --model codex --effort high --max-blocks 20 --weekly-rise 12 --weekly-max 83 --final-marker "$marker" "${exp[@]}"
  rc=$?
  mkdir -p "$HERE/runs/$run"
  ( cd "$LOGS/$run" && cp -R codex_version.txt context_audit.json context_audit.txt context_sent.txt preflight.txt sandbox_info.json \
       state.json tool_calls.jsonl turns usage.jsonl "$HERE/runs/$run/" 2>/dev/null )
  cp "<LAB>/runs/$run/task.txt" "$HERE/runs/$run/"; ( cd "$HERE/runs/$run" && shasum -a 256 task.txt > task_sha256.txt )
  "$PY" "$A/converse/report.py" "$LOGS/$run" --json "$HERE/runs/$run/report.json"
  [ $rc -eq 0 ] || { echo "ROUND STOPPED after $run (converse exit $rc)"; exit 1; }
done
echo "ROUND COMPLETE ($(date -u +%FT%TZ))"
