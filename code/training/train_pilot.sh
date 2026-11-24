#!/usr/bin/env bash
# Pilot LoRA for ONE puppy with finetrainers (Wan2.1-T2V-1.3B). Resumable and safe if the server dies:
#  - pulls earlier checkpoints from the bucket and resumes from the latest one,
#  - uploads checkpoints (+ LoRA weights + log) to the bucket every 2 minutes while training.
#   ./training/train_pilot.sh pupA        env: STEPS (default 1100), CKPT_EVERY (default 275 = every 25%)
set -uo pipefail
PUPPY=$1
STEPS=${STEPS:-1100}; CKPT_EVERY=${CKPT_EVERY:-275}
WORKROOT=${WORKROOT:-$HOME/pilot}; PREFIX=${BUCKET_PREFIX:-pilot}; LR=${LR:-1e-4}; CKPT_LIMIT=${CKPT_LIMIT:-4}; RES=${RES:-"81, 480, 832"}; RANK=${RANK:-16}; TARGET=${TARGET:-"blocks.*(to_q|to_k|to_v|to_out.0)"}; WEIGHT=${WEIGHT:-logit_normal}; SCHED=${SCHED:-constant_with_warmup}; FLOW_SHIFT=${FLOW_SHIFT:-3.0}   # training sigmas shifted like the inference scheduler (flow_shift 3.0)   # v2 run: WORKROOT=$HOME/pilot2 BUCKET_PREFIX=pilot2
BUCKET=${BUCKET:-gs://<bucket>}
MODEL=${MODEL:-$HOME/models/Wan2.1-T2V-1.3B-Diffusers}
PY=${PYTHON:-$HOME/venv_train/bin/python}
WORK=$WORKROOT/$PUPPY; OUT=$WORK/train_out; DATA=$WORK/train_data
FINAL=$(printf '%06d' "$STEPS")
mkdir -p "$OUT"
gcloud storage rsync --recursive "$BUCKET/$PREFIX/$PUPPY/train_out" "$OUT" > /dev/null 2>&1 || true
if [ -d "$OUT/lora_weights/$FINAL" ]; then echo "[train] $PUPPY already trained to step $STEPS"; exit 0; fi
cat > "$OUT/training.json" <<JSON
{"datasets": [{"data_root": "$DATA", "dataset_type": "video", "video_resolution_buckets": [[$RES]], "reshape_mode": "bicubic"}]}
JSON
RESUME=()
ls "$OUT"/finetrainers_step_* > /dev/null 2>&1 && RESUME=(--resume_from_checkpoint latest)
( while true; do gcloud storage rsync --recursive --exclude='precomputed/.*' "$OUT" "$BUCKET/$PREFIX/$PUPPY/train_out" > /dev/null 2>&1; sleep 120; done ) &
UPLOADER=$!
cd "$HOME/finetrainers"
export WANDB_MODE=offline NCCL_P2P_DISABLE=1 TORCH_NCCL_ENABLE_MONITORING=0
# Settings: rank 16 / alpha 16 LoRA on the attention projections, batch 1, lr 1e-4 (finetrainers' Wan example uses 5e-5 for 3000 steps; we train 1100),
# gradient checkpointing, logit-normal flow weighting, full 81 x 480 x 832 clips (smoke test: ~13 GB, 8.5 s/step).
"$PY" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 --rdzv_backend c10d --rdzv_endpoint="localhost:0" train.py \
  --parallel_backend ptd --pp_degree 1 --dp_degree 1 --dp_shards 1 --cp_degree 1 --tp_degree 1 \
  --model_name wan --pretrained_model_name_or_path "$MODEL" \
  --dataset_config "$OUT/training.json" --dataset_shuffle_buffer_size 10 --enable_precomputation --precomputation_items 40 --precomputation_once \
  --dataloader_num_workers 0 --flow_weighting_scheme "$WEIGHT" --flow_shift "$FLOW_SHIFT" \
  --training_type lora --seed 42 --batch_size 1 --train_steps "$STEPS" --rank "$RANK" --lora_alpha "$RANK" \
  --target_modules "$TARGET" --gradient_accumulation_steps 1 --gradient_checkpointing \
  --checkpointing_steps "$CKPT_EVERY" --checkpointing_limit "$CKPT_LIMIT" --enable_slicing --enable_tiling \
  --optimizer adamw --lr "$LR" --lr_scheduler "$SCHED" --lr_num_cycles 1 --lr_warmup_steps 50 --beta1 0.9 --beta2 0.99 --weight_decay 1e-4 --epsilon 1e-8 --max_grad_norm 1.0 \
  --tracker_name "finetrainers-wan-$PUPPY" --output_dir "$OUT" --init_timeout 600 --nccl_timeout 600 --report_to none "${RESUME[@]}" 2>&1 | tee -a "$OUT/train.log"
RC=${PIPESTATUS[0]}
kill $UPLOADER 2> /dev/null
gcloud storage rsync --recursive --exclude='precomputed/.*' "$OUT" "$BUCKET/$PREFIX/$PUPPY/train_out" > /dev/null 2>&1
[ "$RC" = 0 ] && [ -d "$OUT/lora_weights/$FINAL" ]
