#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# The first argument is a single adapter/run folder, not its parent.
# For separate environments:
# TRAIN_PYTHON=/path/to/train/python bash runner.sh RUN --mode both --stage inference
# EVAL_PYTHON=/path/to/eval/python bash runner.sh RUN --mode both --stage scoring
# Repeat with --mode mismatch for the matched adapter's swapped-image control.
# With --stage both, inference and scoring run sequentially in their own environments.
if [ "$#" -eq 0 ]; then
    set -- --help
fi
stage=both
args=()
passthrough=false
while [ "$#" -gt 0 ]; do
    case "$1" in
        --stage)
            [ "$#" -ge 2 ] || { echo "Missing value for --stage" >&2; exit 2; }
            stage="$2"; shift 2 ;;
        --stage=*)
            stage="${1#--stage=}"; shift ;;
        -h|--help|--check-only)
            passthrough=true; args+=("$1"); shift ;;
        *)
            args+=("$1"); shift ;;
    esac
done
case "$stage" in
    inference|scoring|both) ;;
    *) echo "Invalid stage: $stage" >&2; exit 2 ;;
esac
if [ "$passthrough" = true ]; then
    exec "${EVAL_PYTHON:-python3}" "$SCRIPT_DIR/run_radeval.py" "${args[@]}" --stage "$stage"
fi
if [ "$stage" = inference ] || [ "$stage" = both ]; then
    "${TRAIN_PYTHON:-python3}" "$SCRIPT_DIR/run_radeval.py" "${args[@]}" --stage inference
fi
if [ "$stage" = scoring ] || [ "$stage" = both ]; then
    "${EVAL_PYTHON:-python3}" "$SCRIPT_DIR/run_radeval.py" "${args[@]}" --stage scoring
fi
