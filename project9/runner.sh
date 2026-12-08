#!/usr/bin/env bash
# Runner for run_radeval.py: activates the pyenv "deeplearning" environment and
# scores a merged LoRA adapter on the rajpurkarlab/ReXGradient-160K test split
# with the RadEval metrics. The comparison is written to radeval.csv next to the
# adapter folder. The first two arguments are the adapter path and the dataset;
# anything beyond them is forwarded to run_radeval.py, e.g.:
#   ./runner.sh adoptors/20261206-221807 rajpurkarlab/ReXGradient-160K
#   ./runner.sh <adapter_dir> <dataset> --quiet --seed 7
#   NUM_SAMPLES=10 METRICS="bleu rouge" ./runner.sh
#
# ADAPTER_DIR is the folder holding adapter_config.json (default: the adapter
# from the 20261206-221807 training run under adoptors/). DATASET is the
# Hugging Face dataset id; its native test split is sampled, and the Questions
# are built with the same STORY_TEMPLATES as sft.py with the Findings field as
# the reference answer, so the evaluation uses the same columns as training.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Activate pyenv and the deeplearning virtualenv
eval "$(pyenv init -)"
pyenv activate deeplearning

ADAPTER_DIR="${ADAPTER_DIR:-adoptors/20261206-214703}"
DATASET="${DATASET:-rajpurkarlab/ReXGradient-160K}"
# Positional arguments take precedence over the environment defaults
if [ "$#" -gt 0 ]; then ADAPTER_DIR="$1"; shift; fi
if [ "$#" -gt 0 ]; then DATASET="$1"; shift; fi
DATASET_CONFIG="${DATASET_CONFIG:-metadata}"
NUM_SAMPLES="${NUM_SAMPLES:-100}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
# Read as separate words: METRICS="bleu rouge radgraph" ./runner.sh
read -r -a METRIC_ARRAY <<< "${METRICS:-bertscore rouge f1chexbert}"

python run_radeval.py \
    "$ADAPTER_DIR" \
    --dataset "$DATASET" \
    --dataset_config "$DATASET_CONFIG" \
    --num_samples "$NUM_SAMPLES" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --metrics "${METRIC_ARRAY[@]}" \
    "$@" 2>&1 | tee radeval_run.out.txt