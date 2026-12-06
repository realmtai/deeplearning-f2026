"""Supervised fine-tuning (SFT) of Qwen/Qwen2.5-VL-3B-Instruct on the
FreedomIntelligence/medical-o1-reasoning-SFT dataset using TRL's SFTTrainer.

The base model is adapted with LoRA: two new tokens (``<|start_think|>`` and
``<|stop_think|>``) are added to the tokenizer, only the embedding rows of
those tokens are made trainable via ``trainable_token_indices``, and training
runs with the LoRA-FA optimizer and a cosine schedule with warmup. The cosine
schedule is built by the Trainer from ``SFTConfig`` so that its total step
count always matches the dataset size.
"""

import argparse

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


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--output_dir", type=str, default="medical-o1-sft-qwen2.5-vl-3b")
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
    # [1, 100] are clamped to that range (e.g. 0 -> 1 and 150 -> 100). The
    # remaining (100% - data_percent)% of the data is held out as the
    # test/eval split; at 100% there is no test split and the full dataset is
    # used for training.
    parser.add_argument("--data_percent", type=float, default=100.0)
    return parser.parse_args()


def main():
    args = parse_args()

    # Load a prompt-completion dataset; loss is computed on the completion only by default
    dataset = load_dataset("FreedomIntelligence/medical-o1-reasoning-SFT", "en")

    def preprocess_function(example):
        completion_text = f"<|start_think|>{example['Complex_CoT']}<|stop_think|>{example['Response']}"
        return {
            "prompt": [{"role": "user", "content": example["Question"]}],
            "completion": [{"role": "assistant", "content": completion_text}],
        }

    dataset = dataset.map(
        preprocess_function,
        remove_columns=["Question", "Response", "Complex_CoT"],
        num_proc=8,
    )
    print(next(iter(dataset["train"])))

    # Clamp the requested percentage into [1, 100] and hold out the remainder
    # as a test split. 100 means "use everything for training".
    data_percent = min(max(args.data_percent, 1.0), 100.0)
    train_fraction = data_percent / 100.0
    if data_percent >= 100.0:
        train_dataset = dataset["train"]
        eval_dataset = None
    else:
        split = dataset["train"].train_test_split(train_size=train_fraction, seed=42)
        train_dataset, eval_dataset = split["train"], split["test"]
    print(
        f"data_percent={data_percent:g}% ({train_fraction:.4%}): "
        f"{len(train_dataset)} train rows, "
        f"{0 if eval_dataset is None else len(eval_dataset)} test rows"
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
            eval_strategy="steps" if eval_dataset is not None else "no",
            eval_steps=args.save_steps if eval_dataset is not None else None,
            per_device_eval_batch_size=args.per_device_train_batch_size,
        ),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        optimizers=(optimizer, None),
    )
    trainer.train()

    # The Trainer only writes a checkpoint when `global_step % save_steps == 0`
    # and never saves at the end of training, so with 19,704 rows, batch size 1
    # and gradient accumulation 4 (4,926 steps) the last checkpoint would be at
    # step 4,900 and the final 26 steps would be lost. Save the adapter (plus
    # the processor, which owns the new special tokens) explicitly here.
    peft_model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()