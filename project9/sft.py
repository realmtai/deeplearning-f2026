"""Supervised fine-tuning (SFT) of Qwen/Qwen2.5-VL-3B-Instruct on the
rajpurkarlab/ReXGradient-160K dataset using TRL's SFTTrainer.

The dataset has no prompt/completion columns, so each row is turned into a
training example at run time. ``--data_use`` decides what the model is
conditioned on:

  text        the synthetic case story only, built from ``PatientSex``,
              ``PatientAge``, ``StudyDescription``, ``Indication`` and
              ``Impression`` via one of ten f-string templates
              (``STORY_TEMPLATES``).
  image       the chest radiograph plus a question-only prompt (a second set of
              ten context templates, ``IMAGE_QUESTION_TEMPLATES``). Those
              templates never mention the ``Impression``, which largely restates
              the ``Findings`` target, so image mode cannot leak the answer.
  all  the case story and the radiograph together: an image-context sentence
              from ``IMAGE_QUESTION_TEMPLATES`` (which names the patient and
              the study and points at the attached film) followed by the full
              story from ``STORY_TEMPLATES``.

The story and context templates carry no question themselves; a question drawn
from ``QUESTION_TEMPLATES`` (harvested from the questions of the old story and
image-question templates) is appended to the prompt in every mode, chosen
deterministically per row by id.

In all three modes the report's ``Findings`` field is the completion (the
Response) and the model, LoRA configuration, optimizer and schedule are
identical, so the runs differ only in their input conditioning. Missing fields
fall back to sensible default phrasing, and a row whose image is not on disk
falls back to the text story (counted in ``info.txt``; use ``--strict_images``
to drop such rows instead).

The base model is adapted with LoRA: two new tokens (``<|start_think|>`` and
``<|stop_think|>``) are added to the tokenizer, only the embedding rows of
those tokens are made trainable via ``trainable_token_indices``, and training
runs with the LoRA-FA optimizer and a cosine schedule with warmup. The cosine
schedule is built by the Trainer from ``SFTConfig`` so that its total step
count always matches the dataset size.

The images are produced by ``sample_data.py``, which downloads and extracts the
``deid_png`` tar parts. Only path strings are stored in the dataset; the PNGs
are opened per batch by ``decode_images``.

Usage:
    ./trainer.sh --data_use text
    ./trainer.sh --data_use image --image_max_pixels 384
    ./trainer.sh --data_use all --image_view frontal
"""

import argparse
import json
import random
import re
import sys
from datetime import datetime
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import constants, hf_hub_download
from peft import LoraConfig, get_peft_model
from peft.optimizers import create_lorafa_optimizer
from PIL import Image
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
)
from trl import SFTConfig, SFTTrainer

DATASET_ID = "rajpurkarlab/ReXGradient-160K"
DATASET_CONFIG = "metadata"
# Folder that holds the extracted images, i.e. the ``--dest/images`` directory
# of sample_data.py. It must contain the ``deid_png`` tree.
HF_IMAGES_ROOT = (
    Path(constants.HF_HUB_CACHE) / f"datasets--{DATASET_ID.replace('/', '--')}" / "images"
)
DEID_DIRNAME = "deid_png"
# The loader split name differs from the sidecar file name for validation.
SIDECAR_SPLIT_NAMES = {"train": "train", "validation": "valid", "test": "test"}
# View positions treated as a frontal projection by --image_view frontal.
FRONTAL_VIEWS = {"AP", "PA", "POSTERO_ANTERIOR", "AP (KUB)"}
# Tokens per radiograph, bounded by image_max_pixels / 28**2, where 28 is the
# effective patch size (patch_size 14 * spatial_merge_size 2).
PATCH_TOKENS = 28

# Qwen2.5-VL is a vision-language model, but the adapters stay inside the
# language model: no LoRA is created in the vision tower, so the film is read
# through frozen weights in every --data_use mode and only the language side is
# adapted. TRL notices that a vision dataset leaves the frozen tower without
# gradients and enables ddp_find_unused_parameters for the DDP case.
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
# The templates carry context only; the question asking for the findings is
# appended separately from QUESTION_TEMPLATES (see select_question below).
#
# Used by --data_use text and --data_use all.
# ---------------------------------------------------------------------------
STORY_TEMPLATES = [
    "{patient} presents for a {study}. The stated indication is: {indication}. "
    "The preliminary impression notes: {impression}.",
    "A {study} was performed on {patient}. The study was ordered because of: "
    "{indication}. The preliminary impression read: {impression}.",
    "{patient} underwent a chest examination ({study}) with the indication "
    "\"{indication}\". The reported impression was \"{impression}\".",
    "Consult note: {patient}, exam type {study}. Reason for the exam: "
    "{indication}. Provisional impression: {impression}.",
    "{patient} arrived for a {study}. The clinical team reported: {indication}. "
    "A preliminary read suggested: {impression}.",
    "Case summary: {patient}. Indication for imaging: {indication}. "
    "The impression states: {impression}.",
    "During a {study} visit, {patient} was examined. The indication on file "
    "is \"{indication}\" and the impression was \"{impression}\".",
    "{patient} is referred for a {study} due to: {indication}. "
    "The preliminary impression documented \"{impression}\".",
    "Radiology request for {patient}: {study}. Reported indication: "
    "{indication}. Preliminary impression: {impression}.",
    "A chest X-ray ({study}) was taken of {patient}. Clinically, the patient "
    "presented with: {indication}. The impression notes: {impression}.",
]


# ---------------------------------------------------------------------------
# Context-only prompts for --data_use image
#
# Same shape as the stories (filled in at run time, one of ten, chosen
# deterministically from the row id) but with no report text in them: only the
# patient and the study name. The Indication and especially the Impression are
# left out on purpose, because the Impression restates most of the Findings
# that the run is trying to predict from the image alone. The question is
# appended separately from QUESTION_TEMPLATES (see select_question below).
# Placeholders: {patient}, {study} (see STORY_TEMPLATES above).
# ---------------------------------------------------------------------------
IMAGE_QUESTION_TEMPLATES = [
    "{patient} has the attached {study}.",
    "The attached {study} belongs to {patient}.",
    "Review this {study} for {patient}.",
    "A {study} was acquired for {patient}.",
    "Radiology request for {patient}: the attached {study}.",
    "{patient}, study attached.",
    "Examine the attached {study} taken on {patient}.",
    "This is the {study} of {patient}.",
    "{patient} underwent the attached {study}.",
    "Look carefully at this {study} for {patient}.",
]


# ---------------------------------------------------------------------------
# Shared question templates
#
# The questions harvested (and de-duplicated) from the question sentences that
# used to be embedded in STORY_TEMPLATES and IMAGE_QUESTION_TEMPLATES. One of
# these is appended to the prompt in every --data_use mode, chosen
# deterministically per row by id, so a row ends with the same question in
# text, image and all mode. No placeholders: the questions follow the
# context, which already names the patient and the study.
# ---------------------------------------------------------------------------
QUESTION_TEMPLATES = [
    # From STORY_TEMPLATES
    "What detailed findings would the radiologist report?",
    "What did the radiologist observe in the findings section?",
    "What are the detailed chest findings?",
    "What observations would appear in the findings?",
    "What radiological findings should be summarized for this patient?",
    "What findings are described in the radiology report?",
    "What do the detailed findings say?",
    "What are the radiologist's findings?",
    "What does the imaging findings report reveal?",
    "What detailed findings should the report contain?",
    "What observations should appear in the findings section?",
    "Which radiological findings does the image show?",
    "Summarize the radiologist's findings.",
    "What does the study reveal about the chest?",
    "What findings would you dictate?",
    "Describe any abnormalities present.",
    "What should the findings section say?",
    "What radiological findings are present?",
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


def study_text(example):
    """StudyDescription, lower-cased, article-free, with a safe default."""
    if _is_missing(example["StudyDescription"]):
        return "chest radiograph"
    return str(example["StudyDescription"]).strip().lower()


def select_question(example):
    """Pick one of the shared QUESTION_TEMPLATES for a row. Seeded by the row
    id with its own prefix, so the question is deterministic and independent
    of the story/context template choice; every mode appends the same question
    for a given row."""
    return random.Random(f"question|{example['id']}").choice(QUESTION_TEMPLATES)


def build_story(example):
    """Fill one of the ten story templates for a ReXGradient-160K row and
    append a randomly selected question. The template choice is seeded by the
    row id so the mapping is deterministic."""
    template = random.Random(str(example["id"])).choice(STORY_TEMPLATES)
    story = template.format(
        patient=describe_patient(example["PatientSex"], example["PatientAge"]),
        study=study_text(example),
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
    return f"{story} {select_question(example)}"


def build_image_question(example):
    """Fill one of the ten context-only templates for a ReXGradient row, used
    by --data_use image, and append a randomly selected question. Seeded by the
    row id like build_story, but with its own prefix so the two selections are
    independent."""
    template = random.Random(f"image_question|{example['id']}").choice(IMAGE_QUESTION_TEMPLATES)
    context = template.format(
        patient=describe_patient(example["PatientSex"], example["PatientAge"]),
        study=study_text(example),
    )
    return f"{context} {select_question(example)}"


def build_all_prompt(example):
    """Build the --data_use all prompt: one image-context template from
    IMAGE_QUESTION_TEMPLATES (names the patient and the study, points at the
    attached radiograph) followed by the full case story from STORY_TEMPLATES
    (build_story), which already ends with the shared question. Both template
    draws reuse the same row-id prefixes as the single-set builders, so a
    given row combines the same context and story on every run."""
    template = random.Random(f"image_question|{example['id']}").choice(IMAGE_QUESTION_TEMPLATES)
    context = template.format(
        patient=describe_patient(example["PatientSex"], example["PatientAge"]),
        study=study_text(example),
    )
    story = build_story(example)
    return f"{context} {story}"


# ---------------------------------------------------------------------------
# Image lookup for --data_use image and --data_use all
#
# The metadata CSV carries no image column. The only join key is the row id,
# 'p{PatientID}_a{AccessionNumber}_s{StudyInstanceUID}', which maps onto the
# tree sample_data.py extracts:
#
#   <images_root>/deid_png/{PatientID}/{AccessionNumber}/studies/{StudyInstanceUID}
#                                          /series/{SeriesInstanceUID}
#                                          /instances/{SOPInstanceUID}.png
#
# The series and instance UIDs are not in the CSV, so the file has to be found
# by listing the study directory. A study holds between one and twenty-nine
# images; one is attached per row.
# ---------------------------------------------------------------------------
def parse_row_id(row_id):
    """'pGRDN.._aGRDN.._s1.2.826..' -> ('GRDN..', 'GRDN..', '1.2.826..')."""
    parts = str(row_id).split("_", 2)
    if len(parts) != 3 or not all(part[:1] in ("p", "a", "s") for part in parts):
        raise ValueError(f"unexpected ReXGradient row id: {row_id!r}")
    return parts[0][1:], parts[1][1:], parts[2][1:]


def first_instance_png(study_dir):
    """First PNG of the first series under a study directory (sorted).

    Listing rather than walking keeps the lookup cheap for the occasional study
    that holds twenty-nine images.
    """
    series_root = study_dir / "series"
    if not series_root.is_dir():
        return None
    for series_dir in sorted(path for path in series_root.iterdir() if path.is_dir()):
        instances_dir = series_dir / "instances"
        if not instances_dir.is_dir():
            continue
        pngs = sorted(instances_dir.glob("*.png"))
        if pngs:
            return pngs[0]
    return None


def load_view_positions(split):
    """Load metadata/{split}_metadata_view_position.json, a dict keyed by row id.

    Each record holds parallel lists ImagePath, ImageViewPosition, ImageShape,
    ImageModality and ImageBodyPart. The paths are relative to a metadata/
    directory ('../deid_png/...'), so the leading '../' is stripped before they
    are joined to --images_root.
    """
    file_name = f"metadata/{SIDECAR_SPLIT_NAMES.get(split, split)}_metadata_view_position.json"
    print(f"Loading view positions from {DATASET_ID}:{file_name}")
    cached = hf_hub_download(DATASET_ID, file_name, repo_type="dataset")
    return json.loads(Path(cached).read_text())


def resolve_image(row_id, images_root, view, view_positions=None):
    """Return a list of zero or one PNG paths for one metadata row."""
    if view == "frontal" and view_positions:
        record = view_positions.get(str(row_id)) or {}
        paths = record.get("ImagePath") or []
        views = record.get("ImageViewPosition") or []
        # Stable sort keeps the original order inside each group, so a frontal
        # view wins when there is one and the first image otherwise.
        ranked = sorted(
            ((str(views[i]).strip().upper() not in FRONTAL_VIEWS, relative)
             for i, relative in enumerate(paths)),
            key=lambda item: item[0],
        )
        for _, relative in ranked:
            candidate = images_root / str(relative).split("../", 1)[-1]
            if candidate.is_file():
                return [str(candidate)]
    patient_id, accession, study_uid = parse_row_id(row_id)
    study_dir = images_root / DEID_DIRNAME / patient_id / accession / "studies" / study_uid
    found = first_instance_png(study_dir)
    return [str(found)] if found else []


def resolve_images(dataset, images_root, view, split="train"):
    """Resolve one image per row of a split, with progress and a miss count.

    Returns (paths, missing), where paths is a list of zero or one element
    lists aligned with the rows of dataset.
    """
    if not (images_root / DEID_DIRNAME).is_dir():
        sys.exit(
            f"No extracted images under {images_root / DEID_DIRNAME}. Run "
            f"sample_data.py first, or point --images_root at the folder that "
            f"contains deid_png/."
        )
    view_positions = load_view_positions(split) if view == "frontal" else None
    row_ids = dataset["id"]
    paths, missing = [], 0
    total = len(row_ids)
    for index, row_id in enumerate(row_ids, start=1):
        found = resolve_image(row_id, images_root, view, view_positions)
        paths.append(found)
        missing += not found
        if index % 10_000 == 0 or index == total:
            print(f"  images resolved: {index:,}/{total:,} rows ({missing:,} without an image)")
    return paths, missing


def decode_images(batch):
    """Open the stored PNG paths on the fly (used with Dataset.with_transform).

    Two reasons the dataset stores paths instead of pixels:

    * A decoded 759x758 RGB array is about 1.7 MB, so materialising the full
      train split would write hundreds of gigabytes into the Arrow cache. The
      transform runs per batch inside the DataLoader workers instead.
    * The radiographs are 16 bit (PIL mode 'I;16', values 0 to 65535). Opening
      them as PIL images and converting to RGB gives the 0 to 255 range the
      processor expects; leaving the path for the decoder reads them at full
      16 bit range and produces normalized pixel values about 250 times too
      large.
    """
    if "images" in batch:
        batch["images"] = [[Image.open(path).convert("RGB") for path in paths]
                           for paths in batch["images"]]
    return batch


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--lora_r", type=int, default=32) # 16-32, 64 is too big
    parser.add_argument("--lora_alpha", type=int, default=128)
    parser.add_argument("--learning_rate", type=float, default=4e-4)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--num_train_epochs", type=float, default=1.0)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--warmup_steps", type=float, default=0.03)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--save_total_limit", type=int, default=3)
    parser.add_argument("--attn_implementation", type=str, default="sdpa")
    parser.add_argument("--data_percent", type=float, default=100.0)
    parser.add_argument("--data_use", "--data-use", dest="data_use",
                        choices=["text", "image", "all"], default="text",
                        help="what the model is conditioned on: the case story "
                             "only, the radiograph plus a question-only prompt, "
                             "or both (default: text)")
    parser.add_argument("--images_root", type=Path, default=HF_IMAGES_ROOT,
                        help=f"folder that contains deid_png/, i.e. the "
                             f"--dest/images directory of sample_data.py "
                             f"(default: {HF_IMAGES_ROOT})")
    parser.add_argument("--image_view", choices=["first", "frontal"], default="first",
                        help="which view of a multi-image study to attach: the "
                             "first series in sorted order, or the frontal AP/PA "
                             "projection from the view position sidecar "
                             "(default: first)")
    parser.add_argument("--image_max_pixels", type=int, default=384,
                        help="image token budget per radiograph, in 28x28 blocks; "
                             "the film is rescaled so it occupies at most this "
                             "many tokens (384 gives a 38x38 grid, 361 tokens)")
    parser.add_argument("--strict_images", action="store_true",
                        help="drop rows whose radiograph is missing instead of "
                             "falling back to the text story")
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
    dataset = load_dataset(DATASET_ID, DATASET_CONFIG)
    uses_images = args.data_use in ("image", "all")

    # Work on the train split only: the validation and test splits are never
    # trained on, and resolving image paths for all 160,000 rows to feed a
    # data_percent slice would be wasted work.
    dataset = dataset["train"].filter(
        lambda example: not _is_missing(example["Findings"]),
        num_proc=8,
    )
    filtered_total = len(dataset)

    def preprocess_function(example):
        findings = str(example["Findings"]).strip()
        images = example.get("images") or []
        if images:
            if args.data_use == "image":
                story = build_image_question(example)
            elif args.data_use == "all":
                story = build_all_prompt(example)
            else:
                story = build_story(example)
            # No chain-of-thought field exists in this dataset, so the think
            # block holds the question and the Findings report is the Response.
            content = [{"type": "image"}, {"type": "text", "text": story}]
        else:
            # No radiograph on disk for this row: fall back to the text story
            # so the row is still usable (or is dropped by --strict_images).
            # The content stays a block list here as well, because Arrow
            # infers one type per column: a shard of plain strings next to a
            # shard of blocks fails the feature alignment inside map(num_proc>1).
            story = build_story(example)
            content = [{"type": "text", "text": story}]
        return {
            "prompt": [{"role": "user", "content": content}],
            "completion": [{"role": "assistant", "content": findings}],
        }

    # Clamp the requested percentage into [1, 100], then select
    # total * data_percent rows (shuffled, fixed seed) for training. The
    # remainder is discarded; there is no test/eval split.
    data_percent = min(max(args.data_percent, 1.0), 100.0)
    train_fraction = data_percent / 100.0
    if data_percent >= 100.0:
        train_dataset = dataset
    else:
        num_train = max(1, int(round(filtered_total * train_fraction)))
        train_dataset = dataset.shuffle(seed=42).select(range(num_train))
    print(
        f"data_percent={data_percent:g}% ({train_fraction:.4%}): "
        f"{len(train_dataset)} train rows out of {filtered_total} total"
    )

    # Resolve the radiograph for every selected row before mapping, so the
    # question and the image block agree on what this row actually has.
    missing_images = 0
    if uses_images:
        image_paths, missing_images = resolve_images(
            train_dataset, args.images_root, args.image_view, split="train"
        )
        if args.strict_images and missing_images:
            keep = [i for i, found in enumerate(image_paths) if found]
            print(f"--strict_images: dropping {len(image_paths) - len(keep)} rows without an image")
            train_dataset = train_dataset.select(keep)
            image_paths = [image_paths[i] for i in keep]
            missing_images = 0
        train_dataset = train_dataset.add_column("images", image_paths)

    # The map below removes the source columns, so keep a handle for the
    # sequence-budget check, which needs the untouched Findings text.
    source_for_budget = train_dataset

    # 'images' must survive the map: TRL picks its vision collator from the
    # presence of that column, and preprocess_function reads it.
    train_dataset = train_dataset.map(
        preprocess_function,
        remove_columns=[c for c in train_dataset.column_names if c != "images"],
        num_proc=8,
    )
    if uses_images:
        # Paths stay in the Arrow cache; the PNGs are decoded per batch.
        train_dataset = train_dataset.with_transform(decode_images)

    sample = train_dataset[0]
    content = sample["prompt"][0]["content"]
    blocks = [block["type"] for block in content] if isinstance(content, list) else "text only"
    print(f"data_use={args.data_use}: sample prompt blocks={blocks}, "
          f"images={len(sample['images']) if 'images' in sample else 0}, "
          f"completion={len(sample['completion'][0]['content'])} chars")

    # The processor is cheap to build, so do it (and the sequence budget check
    # below) before loading the model weights, to fail fast on a bad
    # --max_length instead of after several gigabytes of download.
    processor = AutoProcessor.from_pretrained(args.model_name)

    # Cap the tokens one radiograph may occupy. Qwen2.5-VL uses 14x14 patches
    # merged 2x2, so 28x28 pixels become one token and a film can use at most
    # image_max_pixels tokens. Setting the attribute is what actually takes
    # effect here: the size={'longest_edge': ...} constructor argument is a no-op
    # on this transformers build, and passing max_pixels at call time only warns.
    # Measured on a 759x758 radiograph: 384 gives a 38x38 grid (361 tokens),
    # while leaving it uncapped costs 729 tokens for the same image.
    if uses_images:
        processor.image_processor.max_pixels = args.image_max_pixels * PATCH_TOKENS**2

    # TRL truncates the concatenated prompt and completion with a hard right cut
    # at max_length, and rejects truncation_mode='keep_end' for vision datasets,
    # so image tokens sitting inside the prompt would be dropped silently. Check
    # the worst case on a sample of the selected rows before training starts.
    probe = source_for_budget.select(range(min(5000, len(source_for_budget))))
    tokenize = processor.tokenizer
    longest_completion = max(len(tokenize(str(findings))["input_ids"]) for findings in probe["Findings"])
    if uses_images:
        # Each mode tokenizes different prompt text (all pairs the image
        # context with the full story), so measure the text that will
        # actually be tokenized for the selected mode.
        prompt_builder = {
            "image": build_image_question,
            "all": build_all_prompt,
        }[args.data_use]
        longest_prompt = max(len(tokenize(prompt_builder(row))["input_ids"]) for row in probe)
        image_tokens = args.image_max_pixels
    else:
        longest_prompt = max(len(tokenize(build_story(row))["input_ids"]) for row in probe)
        image_tokens = 0
    budget = longest_prompt + image_tokens + longest_completion + 32
    print(f"sequence budget: prompt {longest_prompt} + image {image_tokens} + completion "
          f"{longest_completion} + 32 overhead = {budget} tokens, max_length={args.max_length}")
    if args.max_length < budget:
        sys.exit(
            f"--max_length {args.max_length} is too small for --data_use {args.data_use}: the "
            f"longest example needs about {budget} tokens. Raise --max_length, lower "
            f"--image_max_pixels, or use --data_use text."
        )

    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_name,
        attn_implementation=args.attn_implementation,
    )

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
    question_note = (" a question appended from QUESTION_TEMPLATES ("
                     f"{len(QUESTION_TEMPLATES)} templates, chosen deterministically "
                     "per row by id)")
    question_source = {
        "text": ("synthetic case story built from PatientSex, PatientAge, "
                 "StudyDescription, Indication, Impression (STORY_TEMPLATES, 10 "
                 "templates, chosen deterministically per row by id)" + question_note),
        "image": ("the radiograph plus a context-only prompt "
                  "(IMAGE_QUESTION_TEMPLATES, "
                  "10 templates, chosen deterministically per row by id; no report "
                  "text is shown to the model)" + question_note),
        "all": ("image-context prompt (IMAGE_QUESTION_TEMPLATES, 10 templates, "
                       "chosen deterministically per row by id) plus the synthetic "
                       "case story built from PatientSex, PatientAge, "
                       "StudyDescription, Indication, Impression (STORY_TEMPLATES, "
                       "10 templates, chosen deterministically per row by id), with "
                       "the radiograph attached to the same turn" + question_note),
    }[args.data_use]
    info = f"""Training run: {args.model_name} LoRA SFT on medical-o1-reasoning-SFT
Start time:   {start_time.isoformat(sep=' ', timespec='seconds')}
End time:     {end_time.isoformat(sep=' ', timespec='seconds')}
Duration:     {end_time - start_time}

Data
  Dataset:          rajpurkarlab/ReXGradient-160K (metadata config, train split)
  Question:         {question_source}
  Response:         Findings field
  data_percent:     {data_percent:g}% used for training """
    info += f"({len(train_dataset)} rows out of {filtered_total} total)"

    # Which --data_use option produced this run, so the adapter folder says so
    # on its own later.
    conditioning = {
        "text": "story text only, no image",
        "image": "image only: radiograph plus a question-only prompt",
        "all": "image and text: radiograph, image-context prompt, and the case story",
    }[args.data_use]
    info += f"""

  Data use
  Mode (--data-use):  {args.data_use}
  Conditioning:       {conditioning}
"""
    if uses_images:
        fallback_note = (
            "0 fell back to the text story"
            if not missing_images
            else f"{missing_images:,} fell back to the text story (--strict_images was off)"
        )
        info += f"""  Image root:         {args.images_root / DEID_DIRNAME}
  Image layout:       deid_png/PatientID/AccessionNumber/studies/StudyInstanceUID/series/*/instances/*.png
  Image lookup:       row id 'p{{PatientID}}_a{{AccessionNumber}}_s{{StudyInstanceUID}}'
  View selection:     {args.image_view}
  Image token cap:    {args.image_max_pixels} blocks of 28x28 (max_pixels={args.image_max_pixels * PATCH_TOKENS**2})
  Rows with image:    {len(train_dataset) - missing_images:,} of {len(train_dataset):,} ({fallback_note})
"""
    else:
        info += "  Images:             none (text mode)\n"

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