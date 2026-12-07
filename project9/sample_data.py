"""Set up the rajpurkarlab/ReXGradient-160K dataset and inspect a sample.

ReXGradient-160K is a gated Hugging Face dataset of 160,000 chest X-ray
studies (273,004 images, 109,487 patients) with free-text radiology
reports. The dataset only exposes the "metadata" config as a
datasets-loadable table (train / validation / test CSVs); the images
themselves ship as tar part files (deid_png.part*) that must be
concatenated and extracted separately:

    cat deid_png.part* > deid_png.tar
    tar -xf deid_png.tar

Each row is one study image and carries the full report structure:
Indication, Comparison, Findings, Impression.

Gated access requires an accepted agreement and a Hugging Face login
(`huggingface-cli login` or HF_TOKEN); the token is read automatically
from the local cache or the environment.

Usage:
    python sample_data.py [--num_rows 5]
"""

import argparse

from datasets import load_dataset

DATASET_ID = "rajpurkarlab/ReXGradient-160K"
CONFIG = "metadata"  # the only datasets-loadable config (CSV metadata tables)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--num_rows",
        type=int,
        default=5,
        help="number of rows to print from the test split (default: 5)",
    )
    parser.add_argument(
        "--max_field_chars",
        type=int,
        default=300,
        help="truncate each field after this many characters (default: 300)",
    )
    return parser.parse_args()


def setup_dataset():
    """Download (or load from cache) the test split of the metadata table."""
    dataset = load_dataset(DATASET_ID, CONFIG, split="test")
    print(f"Loaded {DATASET_ID} [{CONFIG}] split=test")
    print(f"  rows:    {len(dataset):,}")
    print(f"  columns: {dataset.column_names}\n")
    return dataset


def print_first_rows(dataset, num_rows, max_field_chars):
    for i, row in enumerate(dataset.select(range(min(num_rows, len(dataset))))):
        print(f"===== Row {i} =====")
        for key, value in row.items():
            text = str(value).replace("\n", " ")
            if len(text) > max_field_chars:
                text = text[:max_field_chars] + f"... [{len(text) - max_field_chars} chars truncated]"
            print(f"  {key}: {text}")
        print()


def main():
    args = parse_args()
    dataset = setup_dataset()
    print_first_rows(dataset, args.num_rows, args.max_field_chars)


if __name__ == "__main__":
    main()