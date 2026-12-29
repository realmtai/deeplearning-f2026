#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Set TRAIN_PYTHON to the training virtualenv's Python if needed.
# Example: bash trainer.sh --mode text --data_percent 30
# Use --check-only to validate the data without starting training.
if [ "$#" -eq 0 ]; then
    set -- --help
fi
exec "${TRAIN_PYTHON:-python3}" "$SCRIPT_DIR/sft.py" "$@"
