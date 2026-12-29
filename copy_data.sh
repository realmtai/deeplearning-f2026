#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Source may be one run folder or the parent containing run folders.
# Include only numeric evaluation summaries, not clinical reports or model weights.
# Keep full/mismatch/smoke files distinct; do not use legacy outcome/analysis.py on them.
if [ "$#" -gt 2 ] || [ "${1:-}" = "--help" ]; then
    echo "Usage: bash copy_data.sh [RUN_OR_RUNS_DIR] [DEST_DIR]"
    exit 0
fi
SRC_DIR="${1:-$HOME/DLMultimodalRuns}"
DEST_ROOT="${2:-$SCRIPT_DIR/outcome/data}"
"${PYTHON:-python3}" - "$SRC_DIR" "$DEST_ROOT" <<'PY'
import csv
import io
import json
import sys
from pathlib import Path

root, dest = (Path(x).expanduser().resolve() for x in sys.argv[1:])
if not root.is_dir():
    raise SystemExit(f"Missing run directory: {root}")
runs = [root] if any(root.glob("v7r1_scores_*.csv")) else sorted(p for p in root.iterdir() if p.is_dir())
count = 0
for run in runs:
    for source in sorted(run.glob("v7r1_scores_*.csv")):
        state_path = source.with_suffix(".json")
        if not state_path.is_file():
            print(f"Skipping {source}: missing corresponding JSON", file=sys.stderr)
            continue
        state = json.loads(state_path.read_text(encoding="utf-8"))
        metrics = state["metrics"]
        required = {"rougeL", "bertscore", "f1chexbert_all_micro_f1", "f1chexbert_5_micro_f1", "green"}
        if not required <= metrics.keys():
            print(f"Skipping incomplete scores: {state_path}", file=sys.stderr)
            continue
        # Retain the score summary and numeric per-study data; do not copy reference/prediction text.
        with source.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            columns = ["index"] + list(metrics)
            if not set(columns) <= set(reader.fieldnames or []):
                raise ValueError(f"CSV columns do not match summary: {source}")
            rows = [{k: row[k] for k in columns} for row in reader]
        if len(rows) != state["samples"] + 1 or rows[-1]["index"] != "mean":
            raise ValueError(f"Incomplete score CSV: {source}")
        out = io.StringIO(newline="")
        writer = csv.DictWriter(out, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
        safe_state = {k: state[k] for k in ("prediction_sha256", "test_manifest_sha256", "samples", "mode", "baseline", "metrics", "per_sample") if k in state}
        contents = {
            source.name: out.getvalue().encode("utf-8"),
            state_path.name: (json.dumps(safe_state, indent=2, allow_nan=False) + "\n").encode("utf-8"),
        }
        target = dest / run.name
        if target.resolve() == run.resolve():
            raise ValueError("Choose a destination separate from the source run")
        for name, data in contents.items():
            path = target / name
            if path.exists() and path.read_bytes() != data:
                raise FileExistsError(f"Preserving existing output: {path}")
        target.mkdir(parents=True, exist_ok=True)
        for name, data in contents.items():
            path = target / name
            if not path.exists():
                path.write_bytes(data)
        count += 1
        print(f"Copied numeric scores: {target / source.name}")
print(f"Done. Collected {count} completed evaluations into {dest}")
PY
