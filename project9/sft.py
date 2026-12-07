"""Supervised fine-tuning (SFT) of Qwen/Qwen2.5-VL-3B-Instruct on the
rajpurkarlab/ReXGradient-160K dataset using TRL's SFTTrainer.

The dataset has no prompt/completion columns, so each row is turned into a
short synthetic case story (the Question) built at run time from
``PatientSex``, ``PatientAge``, ``StudyDescription``, ``Indication`` and
``Impression`` via one of ten f-string templates, and the report's
``Findings`` field is used as the completion (the Response). Missing fields
fall back to sensible default phrasing.

The base model is adapted with LoRA: two new tokens (``<|start_think|>`` and
``<|stop_think|>``) are added to the tokenizer, only the embedding rows of
those tokens are made trainable via ``trainable_token_indices``, and training
runs with the LoRA-FA optimizer and a cosine schedule with warmup. The cosine
schedule is built by the Trainer from ``SFTConfig`` so that its total step
count always matches the dataset size.
"""

import argparse
import random
import re
from datetime import datetime
from pathlib import Path

from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from peft.optimizers import create_lorafa_optimizer
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
)
from trl import SFTConfig, SFTTrainer

# The medical-o1 dataset is text-only, but Qwen2.5-VL is a vision-language
# model. Restrict LoRA to the linear layers of the language model so no
# adapters are created in the (never-trained) vision tower, which also avoids
# DDP having to hunt for unused parameters every step.
#
# Must stay a plain string: PEFT matches `target_modules` strings with
# `re.fullmatch`, and a compiled `re.Pattern` crashes `get_peft_model` inside
# `_check_tied_modules` ("'re.Pattern' object is not iterable").
LANGUAGE_MODEL_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


# Directory (relative to this script) where each run gets its own
# date-time-stamped subfolder holding the LoRA weights and info.txt.
RUNS_DIR = Path(__file__).resolve().parent / "adoptors"

# ---------------------------------------------------------------------------
# Synthetic case stories for ReXGradient-160K
#
# Each template is an f-string-style story filled in at run time from the
# source row. The story is the Question; the radiology report's Findings
# field is the Response. Placeholders:
#   {patient}      -> "a 62-year-old female patient" (defaults when missing)
#   {study}        -> StudyDescription, lower-cased, article-free (default
#                     "chest radiograph" when missing; templates supply the
#                     article so nothing ever doubles up)
#   {indication}   -> Indication (default when missing)
#   {impression}   -> Impression (default when missing)
# Every template ends with a question asking for the findings.
# ---------------------------------------------------------------------------
STORY_TEMPLATES = [
    "{patient} presents for a {study}. The stated indication is: {indication}. "
    "The preliminary impression notes: {impression}. "
    "What detailed findings would the radiologist report?",
    "A {study} was performed on {patient}. The study was ordered because of: "
    "{indication}. The preliminary impression read: {impression}. "
    "What did the radiologist observe in the findings section?",
    "{patient} underwent a chest examination ({study}) with the indication "
    "\"{indication}\". The reported impression was \"{impression}\". "
    "What are the detailed chest findings?",
    "Consult note: {patient}, exam type {study}. Reason for the exam: "
    "{indication}. Provisional impression: {impression}. "
    "What observations would appear in the findings?",
    "{patient} arrived for a {study}. The clinical team reported: {indication}. "
    "A preliminary read suggested: {impression}. "
    "What radiological findings should be summarized for this patient?",
    "Case summary: {patient}. Indication for imaging: {indication}. "
    "The impression states: {impression}. "
    "What findings are described in the radiology report?",
    "During a {study} visit, {patient} was examined. The indication on file "
    "is \"{indication}\" and the impression was \"{impression}\". "
    "What do the detailed findings say?",
    "{patient} is referred for a {study} due to: {indication}. "
    "The preliminary impression documented \"{impression}\". "
    "What are the radiologist's findings?",
    "Radiology request for {patient}: {study}. Reported indication: "
    "{indication}. Preliminary impression: {impression}. "
    "What does the imaging findings report reveal?",
    "A chest X-ray ({study}) was taken of {patient}. Clinically, the patient "
    "presented with: {indication}. The impression notes: {impression}. "
    "What detailed findings should the report contain?",
]


def _is_missing(value):
    """True for None, NaN, and blank/placeholder strings from the CSV."""
    if value is None:
        return True
    if isinstance(value, float):  # pandas/datasets represent nulls as NaN
        return value != value
    text = str(value).strip()
    return text == "" or text.lower() in ("nan", "none", "null")


def format_age(age):
    """'062Y' -> '62-year-old', '033M' -> '3-month-old', '024D' ->
    '24-day-old'; None for missing or unexpected formats."""
    if _is_missing(age):
        return None
    match = re.fullmatch(r"(\d{1,3})([YMD])", str(age).strip().upper())
    if not match:
        return None
    number, unit = int(match.group(1)), match.group(2)
    return {
        "Y": f"{number}-year-old",
        "M": f"{number}-month-old",
        "D": f"{number}-day-old",
    }[unit]


def describe_patient(sex, age):
    """Build a short patient description, e.g. 'a 62-year-old female patient'.
    Missing sex/age are simply omitted; if both are missing the default
    'a patient' is used."""
    parts = []
    age_text = format_age(age)
    if age_text is not None:
        parts.append(age_text)
    sex_text = {"M": "male", "F": "female"}.get(str(sex).strip().upper() if not _is_missing(sex) else "")
    if sex_text is not None:
        parts.append(sex_text)
    if not parts:
        return "a patient"
    description = " ".join(parts) + " patient"
    # Choose the article from how the leading word sounds: a number takes
    # 'an' when its English spelling starts with a vowel sound (8, 11, 18),
    # otherwise the first letter of the leading word decides.
    leading = description.split()[0]
    number = re.match(r"\d+", leading)
    if number:
        article = "an " if int(number.group()) in (8, 11, 18) else "a "
    else:
        article = "an " if leading[0].lower() in "aeiou" else "a "
    return article + description


def _strip_period(text):
    """Remove trailing sentence periods so templates never render '..'."""
    return text.rstrip().rstrip(".")


def build_story(example):
    """Fill one of the ten templates for a ReXGradient-160K row. The template
    choice is seeded by the row id so the mapping is deterministic."""
    template = random.Random(str(example["id"])).choice(STORY_TEMPLATES)
    return template.format(
        patient=describe_patient(example["PatientSex"], example["PatientAge"]),
        study=(
            str(example["StudyDescription"]).strip().lower()
            if not _is_missing(example["StudyDescription"])
            else "chest radiograph"
        ),
        indication=(
            _strip_period(str(example["Indication"]).strip())
            if not _is_missing(example["Indication"])
            else "no specific indication documented"
        ),
        impression=(
            _strip_period(str(example["Impression"]).strip())
            if not _is_missing(example["Impression"])
            else "no impression recorded"
        ),
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=128)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    # medical-o1 completions are long (CoT plus answer); keep enough context so
    # truncation does not cut off the Response at the end of the completion.
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--num_train_epochs", type=float, default=1.0)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--save_total_limit", type=int, default=3)
    parser.add_argument("--attn_implementation", type=str, default="sdpa")
    # Percentage of the dataset to use for training, as a free continuous
    # value anywhere from 1% to 100% (e.g. 0.5, 12.5, 33.3). Values outside
    # [1, 100] are clamped to that range (e.g. 0 -> 1 and 150 -> 100).
    # total * data_percent rows are selected (shuffled with a fixed seed)
    # for training; the rest is discarded. There is no test/eval split.
    parser.add_argument("--data_percent", type=float, default=100.0)
    return parser.parse_args()


def main():
    args = parse_args()

    # Create a new date-time-stamped run folder under adoptors/ and use it as
    # the output directory for both checkpoints and the final adapter.
    start_time = datetime.now()
    run_dir = RUNS_DIR / start_time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir = str(run_dir)

    # Load the (gated) ReXGradient-160K metadata config; only the train split
    # is used. Fields: id, AccessionNumber, StudyInstanceUid, PatientSex,
    # PatientAge, StudyDate, StudyDescription, Indication, Comparison,
    # Findings, Impression.
    dataset = load_dataset("rajpurkarlab/ReXGradient-160K", "metadata")

    # Drop rows with no report body to learn from.
    dataset = dataset.filter(
        lambda example: not _is_missing(example["Findings"]),
        num_proc=8,
    )

    def preprocess_function(example):
        story = build_story(example)
        findings = str(example["Findings"]).strip()
        # No chain-of-thought field exists in this dataset, so the think block
        # holds a short instruction and the Findings report is the Response.
        completion_text = (
            "<|start_think|>Review the patient case and report the "
            f"detailed imaging findings.<|stop_think|>{findings}"
        )
        return {
            "prompt": [{"role": "user", "content": story}],
            "completion": [{"role": "assistant", "content": completion_text}],
        }

    dataset = dataset.map(
        preprocess_function,
        remove_columns=dataset["train"].column_names,
        num_proc=8,
    )
    print(next(iter(dataset["train"])))

    # Clamp the requested percentage into [1, 100], then select
    # total * data_percent rows (shuffled, fixed seed) for training. The
    # remainder is discarded; there is no test/eval split.
    data_percent = min(max(args.data_percent, 1.0), 100.0)
    train_fraction = data_percent / 100.0
    if data_percent >= 100.0:
        train_dataset = dataset["train"]
    else:
        total = len(dataset["train"])
        num_train = max(1, int(round(total * train_fraction)))
        train_dataset = dataset["train"].shuffle(seed=42).select(range(num_train))
    print(
        f"data_percent={data_percent:g}% ({train_fraction:.4%}): "
        f"{len(train_dataset)} train rows out of {len(dataset['train'])} total"
    )

    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_name,
        attn_implementation=args.attn_implementation,
    )
    processor = AutoProcessor.from_pretrained(args.model_name)

    # we define our new tokens and add them to the tokenizer as special tokens
    special_tokens = ["<|start_think|>", "<|stop_think|>"]
    processor.tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})

    # make room for new tokens in the embedding matrix if it isn't big enough already
    base_model.resize_token_embeddings(
        max(len(processor.tokenizer), base_model.get_input_embeddings().num_embeddings)
    )

    # LoRA on the language-model linears, plus `trainable_token_indices`
    # targeting the embedding layer `embed_tokens` and specifically the rows of
    # the new tokens added above.
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=LANGUAGE_MODEL_TARGETS,
        trainable_token_indices={
            "embed_tokens": processor.tokenizer.convert_tokens_to_ids(special_tokens)
        },
    )
    peft_model = get_peft_model(base_model, lora_config)
    peft_model.print_trainable_parameters()

    # TRL's fused LM head reads `lm_head.bias` on every forward, but PEFT's
    # `TrainableTokensWrapper` (created for `trainable_token_indices`, and also
    # applied to the lm_head because its weights are tied to `embed_tokens`)
    # only exposes `weight` and raises AttributeError for any other attribute.
    # Qwen's LM head has no bias, so expose it explicitly as `None`, matching
    # the plain nn.Linear case.
    lm_head = peft_model.get_base_model().get_output_embeddings()
    if not hasattr(lm_head, "bias"):
        lm_head.bias = None

    optimizer = create_lorafa_optimizer(
        model=peft_model,
        lr=args.learning_rate,
    )

    # Train the model with SFTTrainer. The cosine scheduler is built by the
    # Trainer from SFTConfig (passing `None` as the scheduler), so its total
    # number of steps always matches the real dataset/epoch configuration
    # instead of a hardcoded guess.
    trainer = SFTTrainer(
        model=peft_model,
        processing_class=processor,
        args=SFTConfig(
            output_dir=args.output_dir,
            learning_rate=args.learning_rate,
            lr_scheduler_type="cosine",
            warmup_steps=args.warmup_steps,
            per_device_train_batch_size=args.per_device_train_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            num_train_epochs=args.num_train_epochs,
            save_steps=args.save_steps,
            save_total_limit=args.save_total_limit,
            max_length=args.max_length,
        ),
        train_dataset=train_dataset,
        optimizers=(optimizer, None),
    )
    trainer.train()
    end_time = datetime.now()

    # The Trainer only writes a checkpoint when `global_step % save_steps == 0`
    # and never saves at the end of training, so the last steps of the final
    # epoch could be lost if training does not end exactly on a checkpoint
    # boundary. Save the adapter (plus the processor, which owns the new
    # special tokens) explicitly here.
    peft_model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)

    # Write a human-readable summary of the run next to the weights.
    info = f"""Training run: {args.model_name} LoRA SFT on medical-o1-reasoning-SFT
Start time:   {start_time.isoformat(sep=' ', timespec='seconds')}
End time:     {end_time.isoformat(sep=' ', timespec='seconds')}
Duration:     {end_time - start_time}

Data
  Dataset:          rajpurkarlab/ReXGradient-160K (metadata config, train split)
  Question:         synthetic case story built from PatientSex, PatientAge,
                    StudyDescription, Indication, Impression (10 templates,
                    chosen deterministically per row by id)
  Response:         Findings field
  data_percent:     {data_percent:g}% used for training """
    info += f"({len(train_dataset)} rows out of {len(dataset['train'])} total)"
    info += """
  Test split:       none

Training info
  Epochs:                   {args.num_train_epochs}
  Per-device train batch:   {args.per_device_train_batch_size}
  Gradient accumulation:    {args.gradient_accumulation_steps}
  Learning rate:            {args.learning_rate}
  LR scheduler:             cosine (warmup_steps={args.warmup_steps})
  Optimizer:                LoRA-FA
  Max sequence length:      {args.max_length}
  Attention implementation: {args.attn_implementation}
  Save steps / limit:       {args.save_steps} / {args.save_total_limit}

LoRA parameters
  r:               {args.lora_r}
  alpha:           {args.lora_alpha}
  target_modules:  {LANGUAGE_MODEL_TARGETS}
  trainable tokens: {special_tokens} on embed_tokens

Outputs (this folder)
  LoRA adapter:    adapter_model.safetensors (saved by peft_model.save_pretrained)
  Processor:       tokenizer/processor files (owns the new special tokens)
  Checkpoints:     checkpoint-* subfolders if save_steps triggered during training
""".format(
        args=args,
        LANGUAGE_MODEL_TARGETS=LANGUAGE_MODEL_TARGETS,
        special_tokens=special_tokens,
    )
    (run_dir / "info.txt").write_text(info)


if __name__ == "__main__":
    main()