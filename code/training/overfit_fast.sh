#!/usr/bin/env bash
# Fast pipeline-validity test: ONE clip, 17 frames at 240p, trained and generated with EXACTLY the same settings.
#   ./training/overfit_fast.sh [LR=5e-4] [STEPS=1500]   -> ~/pilot2/overfit_fast/{train_out,generated}, grid at ~/pilot2/overfit_fast/grid.png, bucket pilot2_diag_fast/
set -u
cd "$(dirname "$0")/.."
LR=${LR:-5e-4}; STEPS=${STEPS:-1500}; NAME=${NAME:-fast}; CFG=${CFG:-5.0}; TRIGGER=${TRIGGER:-zorvik}   # extra env passed to train_pilot.sh: RANK TARGET WEIGHT
PY=$HOME/venv_train/bin/python; W=$HOME/pilot2/overfit_$NAME
export HF_HOME=${HF_HOME:-$HOME/hf_home} HF_HUB_OFFLINE=1
rm -rf "$W"; mkdir -p "$W"
$PY training/make_training_folder.py --data "$HOME/bucket_data/dataset/pupA" --manifest dataset_manifest/pupA_train.jsonl --out "$W/train_data" --only train_000 --trigger "$TRIGGER" --old-trigger pupa
ffmpeg -v error -y -i "$W/train_data/videos/train_000.mp4" -frames:v 17 -vf scale=416:240 -c:v libx264 -pix_fmt yuv420p -crf 12 "$W/small.mp4" && mv "$W/small.mp4" "$W/train_data/videos/train_000.mp4"
WORKROOT=$HOME/pilot2 BUCKET_PREFIX=pilot2_diag_$NAME STEPS=$STEPS CKPT_EVERY=250 CKPT_LIMIT=2 LR=$LR RES="17, 240, 416" FLOW_SHIFT=3.0 ./training/train_pilot.sh overfit_$NAME || { echo "TRAIN FAILED"; exit 1; }
CK=""; for s in $(seq 250 250 "$STEPS"); do CK="$CK $s"; done
$PY analysis/generate_pilot.py --puppy pupA --work "$W" --prefix pilot2_diag_$NAME --cfg $CFG --name overfit_$NAME --ckpts $CK --seeds 0 --manifest-split train --only-ids train_000 --trigger "$TRIGGER" --old-trigger pupa \
  --frames 17 --height 240 --width 416 --steps 30 --no-upload || { echo "GEN FAILED"; exit 1; }
$PY analysis/overfit_grid.py --train "$W/train_data/videos/train_000.mp4" --gen "$W/generated" --out "$W/grid.png"
