#!/usr/bin/env bash
# Runner for sft.py: activates the pyenv "deeplearning" environment and
# launches the SFT training script. STDOUT and STDERR are streamed to the
# console and simultaneously written to last_run.out.txt (overwritten on each
# run). Any arguments passed to this script are forwarded to sft.py, e.g.:
#   ./trainer.sh --max_length 8192 --learning_rate 2e-4
#
# --data_percent controls the percentage of the dataset used for training,
# from 1 to 100 (e.g. 1, 2.5, 12.5, 100). Values outside [1, 100] are clamped,
# so 0 becomes 1 and 150 becomes 100. total * data_percent rows are used for
# training and the rest is discarded; there is no test split.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Activate pyenv and the deeplearning virtualenv
eval "$(pyenv init -)"
pyenv activate deeplearning

python sft.py \
    --model_name "Qwen/Qwen2.5-VL-3B-Instruct" \
    --lora_r 64 \
    --lora_alpha 128 \
    --learning_rate 1e-4 \
    --max_length 4096 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --warmup_steps 100 \
    --save_steps 100 \
    --save_total_limit 3 \
    --attn_implementation sdpa \
    --data_percent 30 \
    "$@" 2>&1 | tee last_run.out.txt
