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
#
# --data_use selects what the model is conditioned on. The response (the
# Findings field) and all training settings are the same in every mode:
#   text        the synthetic case story only (default)
#   image       the radiograph plus a question-only prompt
#   all  the radiograph plus the case story
# The image modes need the extracted PNGs from sample_data.py under
# --images_root (default: the Hugging Face cache), and cap the tokens per film
# with --image_max_pixels (in 28x28 blocks, so 384 means about 361 tokens).
# --image_view frontal picks the AP/PA projection from the view position
# sidecar instead of the first series in sorted order.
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
    --max_length 1024 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --warmup_steps 100 \
    --save_steps 100 \
    --save_total_limit 3 \
    --attn_implementation sdpa \
    --data_percent 50 \
    --data_use text \
    "$@" 2>&1
