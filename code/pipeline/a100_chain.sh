#!/usr/bin/env bash
# The whole pilot chain on the A100, unattended and restartable (re-run it any time; finished steps are skipped via markers in the bucket):
#   wait for the dataset in the bucket -> download train clips -> check -> train pupA -> generate pupA -> train pupB -> generate pupB -> review pack
# Start:  nohup ./pipeline/a100_chain.sh >> ~/pipeline_logs/chain.log 2>&1 &
# One GPU job at a time. Results are uploaded as they appear (bucket: pilot/...). Failures are written to pilot/_state/FAILED.txt.
set -u
cd "$(dirname "$0")/.."
BUCKET=${BUCKET:-gs://<bucket>}
PY=${PYTHON:-$HOME/venv_train/bin/python}
export HF_HOME=${HF_HOME:-$HOME/hf_home} HF_HUB_OFFLINE=1
log() { echo "[$(date -u +%FT%TZ)] $*"; }
done_() { gcloud storage ls "$BUCKET/pilot/_state/$1" > /dev/null 2>&1; }
mark() { date -u +%FT%TZ | gcloud storage cp - "$BUCKET/pilot/_state/$1" > /dev/null 2>&1; }
fail() { log "FAILED: $*"; echo "[$(date -u +%FT%TZ)] $*" | gcloud storage cp - "$BUCKET/pilot/_state/FAILED.txt" > /dev/null 2>&1; exit 1; }
gpu_free() { while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2> /dev/null)" ]; do log "GPU busy, waiting"; sleep 60; done; }
trigger() { [ "$1" = pupA ] && echo pupa || echo pupb; }

git pull -q --ff-only 2> /dev/null || log "git pull skipped"

if ! done_ data_ready; then
  log "waiting for the full dataset (marker dataset/_DONE.json with 120 clips)"
  until [ "$(gcloud storage cat "$BUCKET/dataset/_DONE.json" 2> /dev/null | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["clips"])' 2> /dev/null)" = 120 ]; do sleep 120; done
  log "dataset complete; downloading TRAIN clips (+captions, manifest)"
  for p in pupA pupB; do
    mkdir -p "$HOME/bucket_data/dataset/$p"
    gcloud storage rsync --recursive --exclude='(.*/)?(frames|mask_frames|sil_head|sil_snout|probe_mask|probe_tag)/.*' "$BUCKET/dataset/$p/train" "$HOME/bucket_data/dataset/$p/train" > /dev/null || fail "download train $p"
    rm -rf "$HOME/pilot/$p/train_data"
    "$PY" training/make_training_folder.py --data "$HOME/bucket_data/dataset/$p" --manifest "dataset_manifest/${p}_train.jsonl" --out "$HOME/pilot/$p/train_data" || fail "prepare $p"
    "$PY" training/verify_train_data.py "$HOME/pilot/$p/train_data" "dataset_manifest/${p}_train.jsonl" "$(trigger $p)" --expect 40 || fail "verify $p"
  done
  mark data_ready
fi
for p in pupA pupB; do
  [ -d "$HOME/pilot/$p/train_data/videos" ] || { # fresh machine: rebuild the folder from the bucket
    mkdir -p "$HOME/bucket_data/dataset/$p"
    gcloud storage rsync --recursive --exclude='(.*/)?(frames|mask_frames|sil_head|sil_snout|probe_mask|probe_tag)/.*' "$BUCKET/dataset/$p/train" "$HOME/bucket_data/dataset/$p/train" > /dev/null
    "$PY" training/make_training_folder.py --data "$HOME/bucket_data/dataset/$p" --manifest "dataset_manifest/${p}_train.jsonl" --out "$HOME/pilot/$p/train_data" > /dev/null
    "$PY" training/verify_train_data.py "$HOME/pilot/$p/train_data" "dataset_manifest/${p}_train.jsonl" "$(trigger $p)" --expect 40 || fail "verify $p"; }
  if ! done_ "train_$p"; then
    for attempt in 1 2 3; do
      gpu_free; log "training $p (attempt $attempt)"
      ./training/train_pilot.sh "$p" && { mark "train_$p"; break; }
      log "training $p failed (attempt $attempt); retrying from the latest checkpoint"; sleep 30
      [ $attempt = 3 ] && fail "training $p failed 3 times, see ~/pilot/$p/train_out/train.log"
    done
  fi
  if ! done_ "gen_$p"; then
    gpu_free; log "generating test videos for $p"
    "$PY" analysis/generate_pilot.py --puppy "$p" > "$HOME/pipeline_logs/gen_$p.log" 2>&1 || fail "generation $p (see ~/pipeline_logs/gen_$p.log)"
    mark "gen_$p"
  fi
done
if ! done_ review; then
  log "review pack"
  for p in pupA pupB; do   # rendered test clips, for the comparison only (never used for training)
    mkdir -p "$HOME/review_data/dataset/$p"
    gcloud storage rsync --recursive --exclude='(.*/)?(frames|mask_frames|sil_head|sil_snout|probe_mask|probe_tag)/.*' "$BUCKET/dataset/$p/test" "$HOME/review_data/dataset/$p/test" > /dev/null
  done
  "$PY" analysis/review_pilot.py --out "$HOME/pilot_review" > "$HOME/pipeline_logs/review.log" 2>&1 || fail "review (see ~/pipeline_logs/review.log)"
  gcloud storage rsync --recursive "$HOME/pilot_review" "$BUCKET/pilot/review" > /dev/null
  mark review
fi
echo "{\"finished\": \"$(date -u +%FT%TZ)\"}" | gcloud storage cp - "$BUCKET/pilot/_ALL_DONE.json" > /dev/null
log "ALL DONE"
