#!/usr/bin/env python3

import csv
import re
import statistics
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
GLOB_PATTERN = "data/*/radeval.csv"
OUTPUT_FILE = BASE_DIR / "analysis.csv"
NON_METRIC_COLUMNS = {"index"}
DATA_PERCENT_RE = re.compile(r"data_percent:\s*([\d.]+)\s*%")


def read_data_percent(run_dir: Path) -> str:
    info_path = run_dir / "info.txt"
    if not info_path.exists():
        return ""
    match = DATA_PERCENT_RE.search(info_path.read_text(encoding="utf-8"))
    return match.group(1) if match else ""


def find_radeval_files(base_dir: Path) -> list[Path]:
    return sorted(
        (p for p in base_dir.glob(GLOB_PATTERN)),
        key=lambda p: str(p.parent.name),
    )


def collect_metric_values(rows: list[dict], metric: str) -> list[float]:
    values = []
    for row in rows:
        raw = (row.get(metric) or "").strip()
        if not raw:
            continue
        try:
            values.append(float(raw))
        except ValueError:
            continue
    return values


def analyse_file(csv_path: Path) -> dict[str, dict[str, float]]:
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = reader.fieldnames or []

    metric_columns = [c for c in fieldnames if c not in NON_METRIC_COLUMNS]

    stats = {}
    for metric in metric_columns:
        values = collect_metric_values(rows, metric)
        if not values:
            continue
        stats[metric] = {
            "mean": round(statistics.fmean(values), 6),
            "median": round(statistics.median(values), 6),
        }
    return stats


def main() -> None:
    csv_files = find_radeval_files(BASE_DIR)
    if not csv_files:
        print(f"No files matched pattern '{GLOB_PATTERN}' under {BASE_DIR}")
        return

    per_run: dict[str, dict[str, dict[str, float]]] = {}
    run_percent: dict[str, str] = {}
    metric_order: list[str] = []
    for csv_path in csv_files:
        run = csv_path.parent.name
        print(f"Processing {csv_path.relative_to(BASE_DIR)} ...")
        stats = analyse_file(csv_path)
        per_run[run] = stats
        run_percent[run] = read_data_percent(csv_path.parent) or run
        for metric in stats:
            if metric not in metric_order:
                metric_order.append(metric)

    def percent_key(run: str) -> float:
        try:
            return float(run_percent[run])
        except ValueError:
            return float("inf")

    runs = sorted(per_run, key=percent_key)
    fieldnames = ["metric"]
    fieldnames.extend(f"{run_percent[run]}%_mean" for run in runs)
    fieldnames.extend(f"{run_percent[run]}%_median" for run in runs)

    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for metric in metric_order:
            row = {"metric": metric}
            for run in runs:
                stats = per_run[run].get(metric)
                row[f"{run_percent[run]}%_mean"] = stats["mean"] if stats else ""
                row[f"{run_percent[run]}%_median"] = stats["median"] if stats else ""
            writer.writerow(row)

    print(
        f"Wrote {len(metric_order)} metric rows and {len(runs)} runs "
        f"to {OUTPUT_FILE.name}"
    )


if __name__ == "__main__":
    main()
