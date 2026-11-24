#!/usr/bin/env bash
# SMOKE TEST ONLY (about 100 LoRA steps) with finetrainers on one GPU. Not real training.
#   ./training/smoke_train.sh <training folder> [steps]
set -e
DATA=$(realpath "$1"); STEPS=${2:-100}
OUT=${OUT:-$HOME/smoke_lora}
MODEL=${MODEL:-$HOME/models/Wan2.1-T2V-1.3B-Diffusers}
mkdir -p "$OUT"
cat > "$OUT/training.json" <<JSON
{"datasets": [{"data_root": "$DATA", "dataset_type": "video", "video_resolution_buckets": [[81, 480, 832]], "reshape_mode": "bicubic"}]}
JSON
cd ~/finetrainers
export WANDB_MODE=offline NCCL_P2P_DISABLE=1 TORCH_NCCL_ENABLE_MONITORING=0
"${PYTHON:-$HOME/venv_train/bin/python}" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 --rdzv_backend c10d --rdzv_endpoint="localhost:0" train.py \
  --parallel_backend ptd --pp_degree 1 --dp_degree 1 --dp_shards 1 --cp_degree 1 --tp_degree 1 \
  --model_name wan --pretrained_model_name_or_path "$MODEL" \
  --dataset_config "$OUT/training.json" --dataset_shuffle_buffer_size 4 --enable_precomputation --precomputation_items 8 --precomputation_once \
  --dataloader_num_workers 0 --flow_weighting_scheme logit_normal \
  --training_type lora --seed 42 --batch_size 1 --train_steps "$STEPS" --rank 32 --lora_alpha 32 \
  --target_modules "blocks.*(to_q|to_k|to_v|to_out.0)" --gradient_accumulation_steps 1 --gradient_checkpointing \
  --checkpointing_steps "$STEPS" --checkpointing_limit 1 --enable_slicing --enable_tiling \
  --optimizer adamw --lr 5e-5 --lr_scheduler constant_with_warmup --lr_warmup_steps 10 --beta1 0.9 --beta2 0.99 --weight_decay 1e-4 --epsilon 1e-8 --max_grad_norm 1.0 \
  --tracker_name finetrainers-wan-smoke --output_dir "$OUT" --init_timeout 600 --nccl_timeout 600 --report_to none
