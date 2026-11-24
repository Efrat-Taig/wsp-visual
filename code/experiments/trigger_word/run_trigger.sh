#!/usr/bin/env bash
# Trigger-word runs (PREREG part B), in order: put exactly the run's files in the sandbox (lora + base.safetensors +
# words.npz = words_trigger.npz), run the conversation with the trigger word set, archive logs and token report into the
# repo. Stops at the first run that does not end COMPLETE and valid, or at 83 % in Codex's record (about 85 % on the
# usage page; the PI's overall stop, 2026-11-24).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); A="$HERE/.."; PY="$HOME/.venvs/wsp-exp0/bin/python"
ANON="$HOME/<outputs-dir>/astra/anon"; C="$HOME/<outputs-dir>/astra/content"; T="$HOME/<outputs-dir>/astra/trigger"; LOGS=<LAB>/logs
if [ $# -gt 0 ]; then RUNS=("$@"); else RUNS=(trig-r01 trig-r02 trig-r03 trig-r04 trig-r05 trig-r06); fi
for run in "${RUNS[@]}"; do
  put=("$C/base.safetensors=base.safetensors" "$T/words_trigger.npz=words.npz" "$ANON/$run/lora.safetensors=lora.safetensors")
  exp=(--expect-weights "base.safetensors=$(stat -f %z "$C/base.safetensors")" --expect-weights "words.npz=$(stat -f %z "$T/words_trigger.npz")"
       --expect-weights "lora.safetensors=$(stat -f %z "$ANON/$run/lora.safetensors")")
  echo "===== $run ($(date -u +%FT%TZ)): lora + base + words (trigger table), final marker Word:"
  "$A/sandbox/put_weights.sh" "${put[@]}" || { echo "TRIGGER ROUND STOPPED: put_weights failed for $run"; exit 1; }
  "$PY" -u "$A/converse/converse.py" "$run" --model codex --effort high --max-blocks 20 --weekly-rise 12 --weekly-max 83 \
       --word-set trigger --final-marker "Word:" "${exp[@]}"
  rc=$?
  mkdir -p "$HERE/runs/$run"
  ( cd "$LOGS/$run" && cp -R codex_version.txt context_audit.json context_audit.txt context_sent.txt preflight.txt sandbox_info.json \
       state.json tool_calls.jsonl turns usage.jsonl "$HERE/runs/$run/" 2>/dev/null )
  cp "<LAB>/runs/$run/task.txt" "$HERE/runs/$run/"; ( cd "$HERE/runs/$run" && shasum -a 256 task.txt > task_sha256.txt )
  "$PY" "$A/converse/report.py" "$LOGS/$run" --json "$HERE/runs/$run/report.json"
  [ $rc -eq 0 ] || { echo "TRIGGER ROUND STOPPED after $run (converse exit $rc)"; exit 1; }
done
echo "TRIGGER ROUND COMPLETE ($(date -u +%FT%TZ))"
