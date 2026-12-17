#!/usr/bin/env bash
# Runner for run_radeval.py: activates the pyenv "deeplearning" environment and
# scores LoRA adapters on the rajpurkarlab/ReXGradient-160K test split with the
# RadEval metrics green, rouge and f1chexbert (the DEFAULT_METRICS of
# run_radeval.py, fixed in the Python file; there is no metrics flag). By
# default it scans the adoptors/ folder and scores every
# adapter that does not have a radeval.csv yet; adapters that already have one
# are skipped. Each comparison is written to
# radeval.csv inside its adapter folder. The first two arguments are the
# adapter path (or a folder to scan) and the dataset; anything beyond them is
# forwarded to run_radeval.py, e.g.:
#   ./runner.sh
#   ./runner.sh adoptors/20261209-132052 rajpurkarlab/ReXGradient-160K
#   ./runner.sh <adapter_dir> <dataset> --seed 7
#   NUM_SAMPLES=10 ./runner.sh
#
# ADAPTER_DIR is an adapter folder (the one holding adapter_config.json) or a
# folder to scan for adapters (default: adoptors). Adapters whose radeval.csv
# already exists are skipped. DATASET is
# the Hugging Face dataset id; its native test split is sampled, and the
# Questions are built with the same STORY_TEMPLATES as sft.py with the Findings
# field as the reference answer, so the evaluation uses the same columns as
# training.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Activate pyenv and the deeplearning virtualenv
eval "$(pyenv init -)"
pyenv activate deeplearning

# Default: scan the whole adoptors/ folder and score every adapter whose
# radeval.csv is missing. A single adapter folder can still be selected with
# the first argument or through ADAPTER_DIR.
ADAPTER_DIR="${ADAPTER_DIR:-adoptors}"
DATASET="${DATASET:-rajpurkarlab/ReXGradient-160K}"
# Positional arguments take precedence over the environment defaults
if [ "$#" -gt 0 ]; then ADAPTER_DIR="$1"; shift; fi
if [ "$#" -gt 0 ]; then DATASET="$1"; shift; fi
DATASET_CONFIG="${DATASET_CONFIG:-metadata}"
NUM_SAMPLES="${NUM_SAMPLES:-100}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"

python run_radeval.py \
    "$ADAPTER_DIR" \
    --dataset "$DATASET" \
    --dataset_config "$DATASET_CONFIG" \
    --num_samples "$NUM_SAMPLES" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    "$@" 2>&1
