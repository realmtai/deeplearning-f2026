#!/usr/bin/env python
"""Score a merged LoRA adapter on the rajpurkarlab/ReXGradient-160K test split.

Usage:
    python run_radeval.py adoptors/20261206-221807
    python run_radeval.py adoptors
    python run_radeval.py <adapter_dir> --dataset rajpurkarlab/ReXGradient-160K\
        --dataset_config metadata --num_samples 100

The RadEval metrics are fixed to DEFAULT_METRICS (green, rouge and
f1chexbert) in this file; there is no CLI flag to change them.

The radeval monkey-patches live in patch.py, ported from
basics/super_simple.py: GREEN runs on Apple Silicon MPS in float16 instead of
CPU in float32, because the radeval library only knows how to select cuda or
cpu for its local GREEN model; GreenMetric._compute_raw forwards the
on_progress callback radeval 2.2.1 accepts but never passes to the scorer,
so the GREEN progress bar advances; F1CheXbert.__init__ redirects its
hard-coded device="cuda" to MPS before the BERT backbone and its 14 heads
are moved; and a count_nonzero wrapper covers the sklearn >= 1.8
incompatibility that breaks f1chexbert scoring. patch.py applies everything
at import time and is imported here only on macOS (sys.platform ==
"darwin"), the platform where MPS replaces CUDA. Every patch must be in
place before RadEval is constructed, because each metric loads its model
inside its constructor.

If the folder passed as adapter_dir is not an adapter itself but a folder full
of adapters (for example ``adoptors/``), it is scanned instead: every direct
subfolder holding an ``adapter_config.json`` is evaluated in name order. An
adapter is skipped only when its ``radeval.csv`` already holds every metric
column. When the CSV exists but some metric columns are missing, the CSV is
processed first to work out which metrics were never performed; those metrics
are then scored from the CSV's own reference and prediction columns (the base
model is not reloaded and no new sample is drawn) and their columns are
appended to the existing CSV. A single adapter folder follows the same rule.

What it does, in order:

1. Reads the base model id from the adapter folder's ``adapter_config.json``
   (same as basic_infer.py), loads that base model, layers the LoRA adapter on
   top and merges it in with ``merge_and_unload``.
2. Loads the native ``test`` split of rajpurkarlab/ReXGradient-160K (metadata
   config, 10000 rows), applies the same "Findings must exist" filter used in
   training, and truly randomly draws ``--num_samples`` (100 by default) rows.
   Pass ``--seed`` only when a reproducible draw is wanted.
3. Builds every prompt exactly like sft.py does, so the evaluation sees the
   same training columns: the Question is the synthetic case story rendered by
   ``sft.build_story`` from PatientSex, PatientAge, StudyDescription,
   Indication and Impression, and the reference answer is the report's
   Findings field.
4. Feeds every sampled story to the merged model and keeps the full generated
   answer.
5. Frees the model so the metrics get the memory back, then runs the RadEval
   metrics strictly one after another: each metric is scored on all
   (reference, prediction) pairs, its scorer is released, and only then does
   the next metric start. Nothing is interleaved or run in parallel.
6. Writes ``radeval.csv`` inside the adapter folder: one row per sampled
   question with the dataset answer (reference), the model answer (prediction)
   and the per-metric scores of that pair (``green``, ``rouge1``, ``rouge2``,
   ``rougeL``, ``f1chexbert_sample_acc_5``, ``f1chexbert_sample_acc_all``),
   plus a final ``mean`` row with the average of every metric column. The
   aggregate scores are also printed to STDOUT as JSON (diagnostics go to
   STDERR).

When the adapter folder already holds ``radeval.csv``, the CSV is processed
first: the header is compared against the columns each default metric writes
and any metric whose columns are absent is scored from the file's own
reference and prediction columns, then appended to the CSV in place. Only
when every metric column is already present is the adapter skipped entirely.
"""

import argparse
import csv
import gc
import json
import os
import re
import sys
from pathlib import Path

# Let unsupported MPS ops fall back to CPU instead of raising. Must be set
# before torch is imported.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

from radeval import RadEval

# Reuse the exact prompt template and missing-value logic from the training
# script so the test questions are built the same way as the training ones.
from sft import _is_missing, build_story

# Workaround for radeval 2.2.1: the vendored RadGraph code still uses
# absolute imports of the old top-level name "RadEval" (e.g.
# `from RadEval.metrics.radgraph._vendor.allennlp.data import ...`), but the
# installed distribution only registers the lowercase `radeval` package.
# Alias the old name to the installed package so those imports resolve
# without modifying the installed package. The default metrics do not need
# this, but it stays so any metric added to DEFAULT_METRICS keeps working.
# Must run before RadEval(...) constructs such a metric (its imports are
# lazy, inside __init__).
sys.modules.setdefault("RadEval", sys.modules["radeval"])

# The radeval monkey-patches (GREEN on MPS in float16, the GreenMetric
# progress callback fix, the F1CheXbert device redirect and the sklearn
# count_nonzero compatibility wrapper) live in patch.py and apply themselves
# at import time. They only matter on macOS, where MPS replaces CUDA, so the
# module is imported only on that platform. The import must happen before any
# RadEval instance is constructed, because each metric loads its model inside
# its constructor.
if sys.platform == "darwin":
    import patch  # noqa: F401 - importing patch.py applies the patches

DEFAULT_DATASET = "rajpurkarlab/ReXGradient-160K"
DEFAULT_DATASET_CONFIG = "metadata"
DEFAULT_METRICS = ["green", "rouge", "f1chexbert"]
DEFAULT_NUM_SAMPLES = 100
# Per-sample CSV column names each default metric produces with per_sample=True,
# kept here so the column order in radeval.csv is stable and known:
#   green                one grounded evaluation score per pair
#   rouge                rouge1, rouge2 and rougeL f-measures per pair
#   f1chexbert           per-pair sample accuracy over the top-5 and all
#                        CheXpert conditions (the metric's per_sample override
#                        returns these keys instead of the aggregate f1 keys)
METRIC_COLUMN_KEYS = {
    "green": ["green"],
    "rouge": ["rouge1", "rouge2", "rougeL"],
    "f1chexbert": ["f1chexbert_sample_acc_5", "f1chexbert_sample_acc_all"],
}
# Findings reports are long; leave room for the full report.
DEFAULT_MAX_NEW_TOKENS = 1024
# The adapter was trained on "<|start_think|>...<|stop_think|>answer"
# completions; drop those markers from the generated text before scoring.
THINK_TAG_RE = re.compile(r"\s*<\|(?:start|stop)_think\|>\s*")


def log(message):
    print(message, file=sys.stderr, flush=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "adapter_dir",
        help="adapter folder (adapter_config.json inside) or a folder to scan "
        "for adapters such as adoptors/; adapters whose output CSV already "
        "holds every metric are skipped, and adapters with a partial CSV get "
        "only the missing metrics scored and appended",
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Hugging Face dataset id")
    parser.add_argument(
        "--dataset_config", default=DEFAULT_DATASET_CONFIG, help="dataset configuration"
    )
    parser.add_argument(
        "--num_samples", type=int, default=DEFAULT_NUM_SAMPLES, help="rows to sample from the test split"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="seed for the random draw (default: no seed, a truly random sample)",
    )
    parser.add_argument("--max_new_tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument(
        "--base_model",
        default=None,
        help="base model to use (default: base_model_name_or_path from adapter_config.json)",
    )
    parser.add_argument(
        "--output_name", default="radeval.csv", help="CSV file name written inside the adapter folder"
    )
    return parser.parse_args()


def load_test_sample(args):
    """Truly randomly draw rows from the dataset's native test split.

    Rows without a Findings body are dropped first, mirroring the filter in
    sft.py, so every sampled pair has a report to score against. With the
    default ``--seed None`` the shuffle is unseeded and the draw is truly
    random; passing ``--seed N`` makes it reproducible.
    """
    dataset = load_dataset(args.dataset, args.dataset_config)
    if "test" not in dataset:
        raise SystemExit(f"{args.dataset} ({args.dataset_config}) has no test split")
    test = dataset["test"].filter(lambda example: not _is_missing(example["Findings"]))
    count = min(args.num_samples, len(test))
    if count < args.num_samples:
        log(f"warning: test split has only {len(test)} usable rows, scoring {count} instead")
    # shuffle then select the first rows: the random draw of the test split
    return test.shuffle(seed=args.seed).select(range(count)), len(test)


def load_merged_model(base_id, adapter_dir):
    """Load the base model and merge the LoRA adapter into it (see basic_infer.py)."""
    # Qwen2.5-VL is a vision-language model and is not registered under
    # AutoModelForCausalLM, so AutoModelForImageTextToText is used instead.
    model = AutoModelForImageTextToText.from_pretrained(
        base_id, dtype=torch.float16, device_map="auto"
    )
    peft_model = PeftModel.from_pretrained(model, str(adapter_dir))
    model = peft_model.merge_and_unload()
    model.eval()
    log("adapter merged into base model")

    # Prefer the processor saved next to the adapter: it carries the two
    # special tokens (<|start_think|>, <|stop_think|>) added during SFT, so the
    # model can emit them and they can be recognised on the way back out.
    try:
        processor = AutoProcessor.from_pretrained(str(adapter_dir))
        log("processor   : adapter folder")
    except Exception as exc:  # noqa: BLE001 - fall back to the base model files
        log(f"adapter processor unusable ({exc}); using the base model processor")
        processor = AutoProcessor.from_pretrained(base_id)
    return model, processor


def free_memory():
    """Hand memory back to the allocator once a model is no longer referenced."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def generate_answers(model, processor, questions, max_new_tokens):
    """Run every question through the merged model and return the full answers."""
    answers = []
    for index, question in enumerate(questions, start=1):
        messages = [{"role": "user", "content": [{"type": "text", "text": question}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], return_tensors="pt").to(model.device)
        with torch.no_grad():
            out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
        new_ids = out_ids[:, inputs.input_ids.shape[1] :]
        # Decode without skipping special tokens, then strip the think markers
        # with a regex: it works whether or not the tokenizer knows them.
        answer = THINK_TAG_RE.sub(" ", processor.batch_decode(new_ids, skip_special_tokens=False)[0])
        answers.append(answer.strip())
        log(f"generated {index}/{len(questions)} ({len(new_ids[0])} new tokens)")
    return answers


def score_metrics(refs, hyps, metrics):
    """Score the metric list strictly one metric at a time.

    Each metric gets its own evaluator, is scored over every (reference,
    prediction) pair, and is released before the next one is constructed, so
    the metrics never share memory or overlap. A metric that fails is logged
    and skipped instead of losing the whole run.
    """
    results = {}
    for name in metrics:
        log(f"metric {name}: start")
        evaluator = None
        try:
            evaluator = RadEval(metrics=[name], per_sample=True, show_progress=True)
            results[name] = evaluator(refs=refs, hyps=hyps)
            log(f"metric {name}: done")
        except Exception as exc:  # noqa: BLE001 - keep the other metrics
            log(f"metric {name}: failed ({exc})")
        del evaluator
        free_memory()
    return results


def metric_columns(metric_scores, count):
    """Flatten {metric: {key: values}} into an ordered list of
    (column_name, per_sample_values_or_None, scalar_or_None) triples.

    Metrics keep the order they were requested in (score_metrics preserves it)
    and each metric's keys are ordered by METRIC_COLUMN_KEYS when the metric is
    known, with any extra keys appended after them.
    """
    used = {}
    columns = []
    for metric_name, scores in metric_scores.items():
        keys = list(scores)
        known = METRIC_COLUMN_KEYS.get(metric_name, [])
        keys = [k for k in known if k in scores] + [k for k in keys if k not in known]
        for key in keys:
            values = scores[key]
            name = key
            # Most metric keys are unique across metrics; only disambiguate real clashes
            if name in used and used[name] != metric_name:
                name = f"{metric_name}.{key}"
            used[name] = metric_name
            if isinstance(values, (list, tuple)) and len(values) == count:
                columns.append((name, list(values), None))
            else:  # aggregate-only metric: no per-pair scores, just the scalar
                columns.append((name, None, values))
    return columns


def format_value(value):
    if value is None:
        return ""
    try:
        return f"{float(value):.6f}"
    except (TypeError, ValueError):
        return str(value)


def write_csv(path, questions, refs, answers, metric_scores):
    """Write per-pair comparison rows plus a mean row; return the summary."""
    count = len(answers)
    columns = metric_columns(metric_scores, count)
    header = ["index", "question", "reference", "prediction"] + [name for name, _, _ in columns]

    means = {}
    for name, per_sample, scalar in columns:
        if per_sample is not None:
            numbers = [float(v) for v in per_sample if isinstance(v, (int, float))]
            means[name] = sum(numbers) / len(numbers) if numbers else None
        elif isinstance(scalar, (int, float)):
            means[name] = float(scalar)

    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for index in range(count):
            row = [index, questions[index], refs[index], answers[index]]
            row += [
                format_value(per_sample[index]) if per_sample is not None else ""
                for _, per_sample, _ in columns
            ]
            writer.writerow(row)
        writer.writerow(
            ["mean", "", "", ""]
            + [format_value(means.get(name)) for name, _, _ in columns]
        )

    return {
        "rows": count,
        "csv": str(path),
        "metrics": {name: value for name, value in means.items() if value is not None},
    }


def read_csv_rows(path):
    """Read a CSV file into a list of rows (empty list when the file has none)."""
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.reader(handle))


def csv_state(path):
    """Report which DEFAULT_METRICS metrics ``path`` already holds.

    Returns None when the file does not exist. Otherwise returns
    ``(header, data_rows, mean_row, missing)``: ``header`` is the first row,
    ``data_rows`` the per-sample rows, ``mean_row`` the trailing "mean" row
    (or None) and ``missing`` the DEFAULT_METRICS entries whose expected
    columns are not all present in the header.
    """
    if not path.is_file():
        return None
    rows = read_csv_rows(path)
    if not rows:
        return [], [], None, list(DEFAULT_METRICS)
    header, *body = rows
    mean_row = body[-1] if body and body[-1] and body[-1][0] == "mean" else None
    data_rows = body[:-1] if mean_row is not None else body
    missing = [
        metric
        for metric in DEFAULT_METRICS
        if not all(key in header for key in METRIC_COLUMN_KEYS.get(metric, [metric]))
    ]
    return header, data_rows, mean_row, missing


def merge_metric_columns(path, metric_scores):
    """Append the columns of ``metric_scores`` to the CSV at ``path`` in place.

    Existing rows and columns are kept untouched. A new column whose name is
    not in the header is appended after the last existing column; one whose
    name already exists (a partially written metric being re-run) overwrites
    that column. The trailing mean row keeps the stored averages of the
    untouched columns and is updated or extended for the new ones; when the
    file has no mean row at all, every column's average is recomputed from
    its cells. Returns the final per-column averages as a dict.
    """
    header, data_rows, mean_row, _missing = csv_state(path)
    count = len(data_rows)
    columns = metric_columns(metric_scores, count)

    positions = {name: index for index, name in enumerate(header)}
    appended = []
    for name, _, _ in columns:
        if name not in positions:
            positions[name] = len(header) + len(appended)
            appended.append(name)
    final_width = max([len(header) + len(appended)] + [len(row) for row in data_rows])

    values = {}  # column name -> formatted string per data row
    means = {}  # column name -> float or None
    for name, per_sample, scalar in columns:
        if per_sample is not None:
            numbers = [float(v) for v in per_sample if isinstance(v, (int, float))]
            means[name] = sum(numbers) / len(numbers) if numbers else None
            values[name] = [
                format_value(per_sample[index]) if index < len(per_sample) else ""
                for index in range(count)
            ]
        else:
            means[name] = float(scalar) if isinstance(scalar, (int, float)) else None
            values[name] = [format_value(scalar)] * count

    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(list(header) + appended)
        for index, row in enumerate(data_rows):
            row = list(row) + [""] * (final_width - len(row))
            for name, _, _ in columns:
                row[positions[name]] = values[name][index]
            writer.writerow(row)
        if mean_row is not None:
            mean_row = list(mean_row) + [""] * (final_width - len(mean_row))
            for name, _, _ in columns:
                if means.get(name) is not None:
                    mean_row[positions[name]] = format_value(means[name])
            writer.writerow(mean_row)
        else:
            mean_row = ["mean", "", "", ""] + [""] * max(0, final_width - 4)
            for position in range(4, final_width):
                numbers = []
                for row in data_rows:
                    try:
                        numbers.append(float(row[position]))
                    except (ValueError, IndexError):
                        pass
                if numbers:
                    mean_row[position] = format_value(sum(numbers) / len(numbers))
            writer.writerow(mean_row)
    return means


def complete_adapter(adapter_dir, csv_path):
    """Score only the metrics missing from an existing radeval.csv.

    The CSV is processed first to find which DEFAULT_METRICS metrics were
    never performed (their columns are absent from the header). The reference
    and prediction answers are read from the CSV itself, so the base model is
    not reloaded and no new sample is drawn; the missing metric columns are
    merged into the existing file. Returns the same summary shape as
    evaluate_adapter, with mode "skipped" when nothing is missing.
    """
    header, data_rows, _mean_row, missing = csv_state(csv_path)
    log(f"adapter   : {adapter_dir}")
    log(f"csv       : {csv_path} ({len(data_rows)} rows)")
    log(f"missing   : {', '.join(missing) if missing else 'none'}")
    if not missing:
        return {
            "adapter": str(adapter_dir),
            "mode": "skipped",
            "reason": "all metrics already present",
            "csv": str(csv_path),
        }
    if "reference" not in header or "prediction" not in header:
        log(f"warning   : {csv_path} lacks reference/prediction columns; cannot rescore")
        return {
            "adapter": str(adapter_dir),
            "mode": "skipped",
            "reason": "csv lacks reference/prediction columns",
            "csv": str(csv_path),
        }
    ref_index = header.index("reference")
    hyp_index = header.index("prediction")
    refs = [row[ref_index] if ref_index < len(row) else "" for row in data_rows]
    hyps = [row[hyp_index] if hyp_index < len(row) else "" for row in data_rows]

    metric_scores = score_metrics(refs, hyps, missing)
    if not metric_scores:
        raise SystemExit("no missing metric produced a result; nothing written")
    means = merge_metric_columns(csv_path, metric_scores)
    log(f"completed : merged {', '.join(metric_scores)} into {csv_path}")
    return {
        "adapter": str(adapter_dir),
        "mode": "completed",
        "rows": len(data_rows),
        "csv": str(csv_path),
        "metrics_added": list(metric_scores),
        "metrics": {name: value for name, value in means.items() if value is not None},
    }


def find_adapter_dirs(root):
    """Direct subfolders of ``root`` that hold an adapter, sorted by name."""
    return sorted(
        (
            path
            for path in root.iterdir()
            if path.is_dir() and (path / "adapter_config.json").is_file()
        ),
        key=lambda path: path.name,
    )


def evaluate_adapter(args, adapter_dir):
    """Score one adapter folder end to end, write its CSV and return the summary.

    When the output CSV already exists, only the metrics missing from it are
    scored and appended (see complete_adapter) instead of running the whole
    pipeline again.
    """
    csv_path = adapter_dir / args.output_name
    if csv_path.is_file():
        return complete_adapter(adapter_dir, csv_path)

    adapter_config = adapter_dir / "adapter_config.json"
    if not adapter_config.is_file():
        raise SystemExit(f"no adapter_config.json in {adapter_dir}")

    base_id = args.base_model or json.loads(adapter_config.read_text())["base_model_name_or_path"]
    log(f"adapter   : {adapter_dir}")
    log(f"base model: {base_id}")
    log(f"dataset   : {args.dataset} ({args.dataset_config}), test split")

    sample, test_size = load_test_sample(args)
    # Same columns the adapter trained on: the template-built story is the
    # Question, the report's Findings is the reference answer.
    questions = [build_story(example) for example in sample]
    refs = [str(example["Findings"]).strip() for example in sample]
    log(
        f"sample    : {len(questions)} truly random rows out of {test_size} "
        f"test-split rows (seed={args.seed if args.seed is not None else 'none'})"
    )

    model, processor = load_merged_model(base_id, adapter_dir)
    answers = generate_answers(model, processor, questions, args.max_new_tokens)
    # Drop both names, not just a local one inside a helper, or the weights stay
    # resident while the metrics load their own models.
    del model, processor
    free_memory()
    log("model released before scoring")

    # refs = dataset answer, hyps = merged model answer, both for the same question
    metric_scores = score_metrics(refs, answers, DEFAULT_METRICS)
    if not metric_scores:
        raise SystemExit("no metric produced a result; nothing written")

    out_path = adapter_dir / args.output_name
    summary = write_csv(out_path, questions, refs, answers, metric_scores)
    summary = {"adapter": str(adapter_dir), **summary}
    log(f"wrote {summary['rows']} scored rows to {out_path}")
    return summary


def run_scan(args, root):
    """Evaluate every adapter under ``root`` that is not fully scored yet.

    Adapters are visited in name order (the timestamp folders sort
    lexicographically, so oldest first). Each folder's CSV is checked for the
    metric columns it holds: folders whose CSV already has every metric are
    logged and skipped, while folders with a partial CSV have only their
    missing metrics scored and appended (folders without a CSV get a full
    run).
    """
    adapters = find_adapter_dirs(root)
    if not adapters:
        raise SystemExit(f"no adapter folders (subfolders with adapter_config.json) under {root}")
    todo, skipped = [], []
    for adapter in adapters:
        state = csv_state(adapter / args.output_name)
        if state is not None and not state[3]:
            log(f"skip      : {adapter.name} ({args.output_name} already holds every metric)")
            skipped.append(adapter.name)
        else:
            todo.append(adapter)
    log(
        f"scan      : {len(adapters)} adapter(s) under {root}, "
        f"{len(todo)} to evaluate, {len(skipped)} skipped"
    )
    summaries = []
    for index, adapter in enumerate(todo, start=1):
        log(f"=== adapter {index}/{len(todo)}: {adapter.name} ===")
        summaries.append(evaluate_adapter(args, adapter))
    print(json.dumps({"scanned": len(adapters), "skipped": skipped, "scored": summaries}, indent=4))


def main():
    args = parse_args()
    target = Path(args.adapter_dir).expanduser().resolve()
    if (target / "adapter_config.json").is_file():
        # Single-adapter mode: check the CSV first. Skip only when every
        # metric is already present; a partial CSV gets its missing metrics
        # completed and a missing CSV gets a full run.
        state = csv_state(target / args.output_name)
        if state is not None and not state[3]:
            log(f"skip      : {target} ({args.output_name} already holds every metric)")
            print(
                json.dumps(
                    {"adapter": str(target), "skipped": True, "csv": str(target / args.output_name)},
                    indent=4,
                )
            )
            return
        print(json.dumps(evaluate_adapter(args, target), indent=4))
    elif target.is_dir():
        # Scan mode: the argument is a folder of adapters such as adoptors/.
        run_scan(args, target)
    else:
        raise SystemExit(f"{target} is neither an adapter folder nor a directory to scan")


if __name__ == "__main__":
    main()