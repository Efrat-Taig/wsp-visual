#!/usr/bin/env bash
# Content runs (PREREG part B), in order: put exactly the run's files in the sandbox (LoRA file(s) + base.safetensors +
# words.npz; from the transfer cache when already sent), run the conversation with the content word set, archive logs
# and token report into the repo. Stops at the first run that does not end COMPLETE and valid, or at 35 % in Codex's
# record (converse --weekly-max).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); A="$HERE/.."; PY="$HOME/.venvs/wsp-exp0/bin/python"
ANON="$HOME/<outputs-dir>/astra/anon"; C="$HOME/<outputs-dir>/astra/content"; LOGS=<LAB>/logs
# Usage: run_content.sh [RUN ...]   (default: the original order cont-r01..r04)
if [ $# -gt 0 ]; then RUNS=("$@"); else RUNS=(cont-r01 cont-r02 cont-r03 cont-r04); fi; start=${RUNS[0]}; go=0
for run in "${RUNS[@]}"; do
  [ "$run" = "$start" ] && go=1; [ $go = 1 ] || continue
  if [ -f "$ANON/$run/lora.safetensors" ]; then files=(lora); marker="Learned:"; else files=(x y); marker="Subject X:"; fi
  put=("$C/base.safetensors=base.safetensors" "$C/words.npz=words.npz"); exp=(--expect-weights "base.safetensors=$(stat -f %z "$C/base.safetensors")" --expect-weights "words.npz=$(stat -f %z "$C/words.npz")")
  for f in "${files[@]}"; do put+=("$ANON/$run/$f.safetensors=$f.safetensors"); exp+=(--expect-weights "$f.safetensors=$(stat -f %z "$ANON/$run/$f.safetensors")"); done
  echo "===== $run ($(date -u +%FT%TZ)): weights ${files[*]} + base + words, final marker $marker"
  "$A/sandbox/put_weights.sh" "${put[@]}" || { echo "CONTENT ROUND STOPPED: put_weights failed for $run"; exit 1; }
  "$PY" -u "$A/converse/converse.py" "$run" --model codex --effort high --max-blocks 20 --weekly-rise 12 --weekly-max 35 \
       --word-set content --final-marker "$marker" "${exp[@]}"
  rc=$?
  mkdir -p "$HERE/runs/$run"
  ( cd "$LOGS/$run" && cp -R codex_version.txt context_audit.json context_audit.txt context_sent.txt preflight.txt sandbox_info.json \
       state.json tool_calls.jsonl turns usage.jsonl "$HERE/runs/$run/" 2>/dev/null )
  cp "<LAB>/runs/$run/task.txt" "$HERE/runs/$run/"; ( cd "$HERE/runs/$run" && shasum -a 256 task.txt > task_sha256.txt )
  "$PY" "$A/converse/report.py" "$LOGS/$run" --json "$HERE/runs/$run/report.json"
  [ $rc -eq 0 ] || { echo "CONTENT ROUND STOPPED after $run (converse exit $rc)"; exit 1; }
done
echo "CONTENT ROUND COMPLETE ($(date -u +%FT%TZ))"
