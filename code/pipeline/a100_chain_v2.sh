#!/usr/bin/env bash
# Retrain run v2 on the A100 (unattended, restartable; markers in the bucket under pilot2/_state/):
#   pupA: train to 25% -> GATE (waits for pilot2/_state/gate_pupA = "ok" or "stop") -> train to 100% -> generate test videos -> review pack
#   pupB: train to 100% with the same settings -> generate test videos   (pupB review pack is built but nobody looks at it yet: "blind")
# Env: LR (required, e.g. 1e-4 or 5e-4). New made-up trigger words replace pupa/pupb in every caption (training and generation).
set -u
cd "$(dirname "$0")/.."
BUCKET=${BUCKET:-gs://<bucket>}; PFX=pilot2
PY=${PYTHON:-$HOME/venv_train/bin/python}
export HF_HOME=${HF_HOME:-$HOME/hf_home} HF_HUB_OFFLINE=1
export WORKROOT=$HOME/pilot2 BUCKET_PREFIX=$PFX LR=${LR:?set LR} CKPT_EVERY=55 CKPT_LIMIT=2
log() { echo "[$(date -u +%FT%TZ)] $*"; }
done_() { gcloud storage ls "$BUCKET/$PFX/_state/$1" > /dev/null 2>&1; }
mark() { echo "${2:-$(date -u +%FT%TZ)}" | gcloud storage cp - "$BUCKET/$PFX/_state/$1" > /dev/null 2>&1; }
fail() { log "FAILED: $*"; echo "[$(date -u +%FT%TZ)] $*" | gcloud storage cp - "$BUCKET/$PFX/_state/FAILED.txt" > /dev/null 2>&1; exit 1; }
gpu_free() { while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2> /dev/null)" ]; do log "GPU busy, waiting"; sleep 60; done; }
trig() { [ "$1" = pupA ] && echo zorvik || echo quelmar; }
old() { [ "$1" = pupA ] && echo pupa || echo pupb; }
mark settings "LR=$LR rank16 steps1100 ckpt_every55 triggers zorvik/quelmar"
for p in pupA pupB; do
  mkdir -p "$HOME/bucket_data/dataset/$p"
  gcloud storage rsync --recursive --exclude='(.*/)?(frames|mask_frames|sil_head|sil_snout|probe_mask|probe_tag)/.*' "$BUCKET/dataset/$p/train" "$HOME/bucket_data/dataset/$p/train" > /dev/null || fail "download $p"
  rm -rf "$WORKROOT/$p/train_data"
  "$PY" training/make_training_folder.py --data "$HOME/bucket_data/dataset/$p" --manifest "dataset_manifest/${p}_train.jsonl" --out "$WORKROOT/$p/train_data" --trigger "$(trig $p)" --old-trigger "$(old $p)" > /dev/null || fail "prepare $p"
  "$PY" training/verify_train_data.py "$WORKROOT/$p/train_data" "dataset_manifest/${p}_train.jsonl" "$(trig $p)" --old-trigger "$(old $p)" --expect 40 || fail "verify $p"
done
train() { # puppy steps
  for attempt in 1 2 3; do
    gpu_free; log "training $1 to step $2 (attempt $attempt)"
    STEPS=$2 ./training/train_pilot.sh "$1" && return 0
    log "training $1 failed (attempt $attempt)"; sleep 30
  done
  fail "training $1 failed 3 times (see $WORKROOT/$1/train_out/train.log)"
}
gen() { gpu_free; "$PY" analysis/generate_pilot.py --root "$WORKROOT" --prefix "$PFX" "$@" >> "$HOME/pipeline_logs/gen_v2.log" 2>&1 || fail "generation $*"; }
# ---- pupA ----
if ! done_ train25_pupA; then train pupA 275; mark train25_pupA; fi
if ! done_ gate_clips_pupA; then
  gen --puppy pupA --ckpts 275 --seeds 0 --manifest-split train --only-ids train_000 --trigger zorvik --old-trigger pupa
  gen --puppy pupA --ckpts 275 --seeds 0 --manifest-split test --only-ids test_000 --trigger zorvik --old-trigger pupa
  mark gate_clips_pupA
fi
log "GATE: waiting for $BUCKET/$PFX/_state/gate_pupA to say ok or stop"
until done_ gate_pupA; do sleep 60; done
[ "$(gcloud storage cat "$BUCKET/$PFX/_state/gate_pupA" 2> /dev/null | head -1)" = ok ] || { log "gate said stop; halting"; exit 0; }
if ! done_ train_pupA; then train pupA 1100; mark train_pupA; fi
if ! done_ gen_pupA; then gen --puppy pupA --trigger zorvik --old-trigger pupa; mark gen_pupA; fi
mkdir -p "$HOME/review_data/dataset/pupA"
gcloud storage rsync --recursive --exclude='(.*/)?(frames|mask_frames|sil_head|sil_snout|probe_mask|probe_tag)/.*' "$BUCKET/dataset/pupA/test" "$HOME/review_data/dataset/pupA/test" > /dev/null
"$PY" analysis/review_pilot.py --puppies pupA --work "$WORKROOT" --out "$HOME/pilot2_review" > "$HOME/pipeline_logs/review_v2.log" 2>&1 || fail "review pupA"
gcloud storage rsync --recursive "$HOME/pilot2_review" "$BUCKET/$PFX/review" > /dev/null && mark review_pupA
# ---- pupB (same settings, blind) ----
if ! done_ train_pupB; then train pupB 1100; mark train_pupB; fi
if ! done_ gen_pupB; then gen --puppy pupB --trigger quelmar --old-trigger pupb; mark gen_pupB; fi
echo "{\"finished\": \"$(date -u +%FT%TZ)\"}" | gcloud storage cp - "$BUCKET/$PFX/_ALL_DONE.json" > /dev/null
log "ALL DONE v2"
