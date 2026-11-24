#!/usr/bin/env bash
# Experiment 0: one Astra run, exactly as Takehi et al. ran Experiment 2 (one `codex exec`, prompt on stdin, no tools).
# Usage: run_astra.sh <run_id>        e.g. run_astra.sh exp0-r01
# Needs: <LAB>/runs/<run_id>/task.txt (built by build_prompt.py), a logged-in isolated CODEX_HOME.
# Refuses to start unless preflight prints PREFLIGHT PASSED. Writes logs OUTSIDE the run folder. Does not score.
set -euo pipefail
RUN_ID=${1:?run id}
ASTRA=<LAB>
RUN=$ASTRA/runs/$RUN_ID
LOGS=$ASTRA/logs/$RUN_ID
CODEX=$ASTRA/cli/node_modules/.bin/codex
export CODEX_HOME=$ASTRA/codex_home
# Fix A (amendment 1, 2026-11-19): Codex reads user skills from $HOME/.agents/skills whatever CODEX_HOME says, so Codex
# runs with HOME = an empty neutral folder (preflight checks it stays empty). Only the codex calls get this HOME.
NEUTRAL_HOME=$ASTRA/home
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$HOME/.venvs/wsp-exp0/bin/python}
MAPPING=$HOME/<outputs-dir>/astra_private/mapping_exp0.json
FORBIDDEN=(circle square triangle disc oval rectangle pyramid wedge 246a5b58 a6a9dfb7 d88aba69 takehi lm_understand sparks)
EFFORT=${EFFORT:-high}     # pre-registered: high. Only the leak test overrides it (EFFORT=low, see leak_test_questions.md)

[ -f "$RUN/task.txt" ] || { echo "missing $RUN/task.txt"; exit 1; }
[ ! -e "$LOGS" ] || { echo "$LOGS exists: a run id is used once"; exit 1; }
mkdir -p "$LOGS"
"$PY" -I "$HERE/../preflight.py" --run-dir "$RUN" --codex-home "$CODEX_HOME" --mapping "$MAPPING" --forbidden "${FORBIDDEN[@]}" \
  --content-exception "task.txt:answer:Answer in this order:" --user-home "$NEUTRAL_HOME" | tee "$LOGS/preflight.txt"
grep -q "^PREFLIGHT PASSED" "$LOGS/preflight.txt" || { echo "preflight did not pass: not running"; exit 1; }

HOME="$NEUTRAL_HOME" "$CODEX" --version > "$LOGS/codex_version.txt"
shasum -a 256 "$RUN/task.txt" > "$LOGS/task_sha256.txt"
START=$(date -u +%FT%TZ); T0=$(date +%s)
cd "$RUN"
set +e
HOME="$NEUTRAL_HOME" "$CODEX" exec --strict-config --skip-git-repo-check --json -m gpt-6-astra \
  -c "model_reasoning_effort=\"$EFFORT\"" -c model_context_window=872000 -c model_auto_compact_token_limit=1000000 \
  -c "model_instructions_file=\"$CODEX_HOME/instructions_neutral.md\"" \
  -o "$LOGS/answer.md" -c 'model_reasoning_summary="detailed"' - < "$RUN/task.txt" > "$LOGS/events.jsonl" 2> "$LOGS/stderr.log"
RC=$?
set -e
END=$(date -u +%FT%TZ); WALL=$(( $(date +%s) - T0 ))
printf '{"run_id": "%s", "rc": %d, "start": "%s", "end": "%s", "wall_s": %d, "effort": "%s", "model": "gpt-6-astra"}\n' "$RUN_ID" $RC "$START" "$END" $WALL "$EFFORT" > "$LOGS/run.json"
# Codex writes its own session log into CODEX_HOME; move it out so the next run starts from a clean home (preflight checks this).
for d in sessions archived_sessions; do [ -d "$CODEX_HOME/$d" ] && mv "$CODEX_HOME/$d" "$LOGS/codex_home_$d"; done
for f in session_index.jsonl; do [ -f "$CODEX_HOME/$f" ] && mv "$CODEX_HOME/$f" "$LOGS/"; done
# Fix C (amendment 1): Codex's databases (thread history, state, memories, logs, goals, queue) hold this run's content;
# move them out too, so every run starts from the same clean home (preflight refuses any leftover database).
mkdir -p "$LOGS/codex_home_db"
# Harness fix (2026-11-19, after run 1): also the dot-files Codex 0.163.0 leaves next to its databases
# (e.g. the empty .sqlite-maintenance.lock); "*.sqlite*" alone skips names starting with a dot.
for f in "$CODEX_HOME"/*.sqlite* "$CODEX_HOME"/.sqlite*; do [ -e "$f" ] && mv "$f" "$LOGS/codex_home_db/"; done
# Fix B (amendment 1): audit what Codex actually sent, from its session record. A failed audit makes the run INVALID.
set +e
"$PY" -I "$HERE/session_audit.py" "$LOGS" --task "$RUN/task.txt" | tee "$LOGS/context_audit.txt"
AUDIT=${PIPESTATUS[0]}
set -e
ls -la "$LOGS"; echo "rc=$RC wall=${WALL}s; logs in $LOGS (score with score.py, outside the run folder)"
[ "$AUDIT" -eq 0 ] || { echo "RUN INVALID: context audit failed (see $LOGS/context_audit.txt)"; exit 2; }
