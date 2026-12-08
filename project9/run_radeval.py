#!/usr/bin/env python
"""Score a merged LoRA adapter on the rajpurkarlab/ReXGradient-160K test split.

Usage:
    python run_radeval.py adoptors/20261206-221807
    python run_radeval.py <adapter_dir> --dataset rajpurkarlab/ReXGradient-160K \
        --dataset_config metadata --num_samples 100 --metrics bertscore rouge f1chexbert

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
6. Writes ``radeval.csv`` next to the adapter folder: one row per sampled
   question with the dataset answer (reference), the model answer (prediction)
   and the per-metric scores of that pair (``bertscore``, ``rouge1``,
   ``rouge2``, ``rougeL``, ``f1chexbert_sample_acc_5``,
   ``f1chexbert_sample_acc_all``), plus a final ``mean`` row with the
   average of every metric column. The aggregate scores are also printed to
   STDOUT as JSON (diagnostics go to STDERR).
"""

import argparse
import csv
import gc
import json
import re
import sys
from pathlib import Path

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
# without modifying the installed package. The default metrics (bertscore,
# rouge, f1chexbert) do not need this, but it stays so `--metrics radgraph`
# keeps working. Must run before RadEval(...) constructs such a metric
# (its imports are lazy, inside __init__).
sys.modules.setdefault("RadEval", sys.modules["radeval"])

DEFAULT_DATASET = "rajpurkarlab/ReXGradient-160K"
DEFAULT_DATASET_CONFIG = "metadata"
DEFAULT_METRICS = ["bertscore", "rouge", "f1chexbert"]
DEFAULT_NUM_SAMPLES = 100
# Per-sample CSV column names each default metric produces with per_sample=True,
# kept here so the column order in radeval.csv is stable and known:
#   bertscore            one F1-style semantic similarity score per pair
#   rouge                rouge1/rouge2/rougeL F-measures per pair
#   f1chexbert           per-pair CheXbert label accuracy for the 5-label and
#                        the all-label (14-label) setups
METRIC_COLUMN_KEYS = {
    "bertscore": ["bertscore"],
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
        help="folder with adapter_config.json and adapter_model.safetensors",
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
        "--metrics", nargs="+", default=DEFAULT_METRICS, help="RadEval metrics, run in this order"
    )
    parser.add_argument(
        "--base_model",
        default=None,
        help="base model to use (default: base_model_name_or_path from adapter_config.json)",
    )
    parser.add_argument(
        "--output_name", default="radeval.csv", help="CSV file name written one level above the adapter folder"
    )
    parser.add_argument(
        "--quiet", action="store_true", help="hide the RadEval progress bars"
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


def score_metrics(refs, hyps, metrics, quiet):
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
            evaluator = RadEval(metrics=[name], per_sample=True, show_progress=not quiet)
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


def main():
    args = parse_args()
    adapter_dir = Path(args.adapter_dir).expanduser().resolve()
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
    metric_scores = score_metrics(refs, answers, args.metrics, args.quiet)
    if not metric_scores:
        raise SystemExit("no metric produced a result; nothing written")

    out_path = adapter_dir / args.output_name
    summary = write_csv(out_path, questions, refs, answers, metric_scores)
    log(f"wrote {summary['rows']} scored rows to {out_path}")
    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()