"""Matched-study Qwen2.5-VL SFT. Run with the training (not RadEval) venv."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import hashlib
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

MODEL = 'Qwen/Qwen2.5-VL-3B-Instruct'


SPLITS = {1:"train_1pct", 5:"train", 10:"train_10pct", 30:"train_30pct", 50:"train_50pct"}
TEST_SHA = "0d369896be4db1d2e9ddfc496e1f06f0da0365271b540a85d46f3a481c1c6f34"


def digest(records):
    return hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()


def data_args(p):
    p.add_argument("--root", type=Path, default=Path.home()/"DLMultimodalData")
    p.add_argument("--meta", type=Path, default=Path.home()/"ReXGradientImages"/"metadata")
    p.add_argument("--allow-other-test", action="store_true",
                   help="Permit a different manifest for a new experiment, not V7R1.")


def load_manifest(a):
    m = json.loads((a.root/"manifest.json").read_text(encoding="utf-8-sig"))
    def ids(key, size):
        rows = m[key]
        u = [r["study_uid"] for r in rows]
        if len(u) != size or len(set(u)) != size or not all(u):
            raise ValueError(f"Invalid split {key}, expected {size} different study IDs")
        return set(u)
    test = ids("test", 100)
    if not a.allow_other_test and digest(m["test"]) != TEST_SHA:
        raise ValueError("Different test records or order from V7R1")
    val = ids("validation", 200)
    if val & test:
        raise ValueError("Validation/test overlap")
    previous = set()
    for pct,key in SPLITS.items():
        if key in m:
            current = ids(key, 1400*pct)
            if current & (test|val) or not previous <= current:
                raise ValueError(f"Split overlap or non-nested subset: {key}")
            previous = current
    return m


def backend():
    import torch
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return "cuda"
    if torch.backends.mps.is_available():
        torch.empty(1, device="mps", dtype=torch.bfloat16)
        return "mps"
    raise RuntimeError("Training/inference requires BF16 CUDA or MPS")


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    data_args(p)
    p.add_argument("--runs", type=Path, default=Path.home()/"DLMultimodalRuns")
    p.add_argument("--check-only", action="store_true", help="Validate the selected splits without loading the model")
    p.add_argument( '--mode', '--data_use', '--data-use', type=lambda x: 'both' if x=='all' else x, choices=['text', 'image', 'both'], default='both')
    p.add_argument('--data_percent', type=int, choices=list(SPLITS), default=1)
    p.add_argument('--max_steps', type=int, default=-1)
    p.add_argument('--lora_r', type=int, default=64)
    p.add_argument('--lora_alpha', type=int, default=128)
    p.add_argument('--learning_rate', type=float, default=1e-4)
    p.add_argument('--warmup_ratio', type=float, default=.03)
    p.add_argument('--gradient_accumulation_steps', type=int, default=4)
    p.add_argument('--save_steps', type=int, default=100)
    p.add_argument('--max_images', type=int, choices=[4], default=4)
    p.add_argument('--visual_tokens', type=int, choices=[512], default=512)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--eval', action=argparse.BooleanOptionalAction, default=True, help='Evaluate validation loss at epoch end')
    p.add_argument('--resume_from_checkpoint', default=None)
    return p.parse_args()


class Studies:
    def __init__(self, records, csv_path, root):
        with csv_path.open(encoding='utf-8-sig', newline='') as f:
            rows = {r['StudyInstanceUid']: r for r in csv.DictReader(f)}
        self.rows = []
        for rec in records:
            r = rows[rec['study_uid']]
            if str(r['id']) != str(rec['row_id']):
                raise ValueError('Manifest row mismatch')
            paths = [root / x for x in rec['images']]
            if not paths or len(set(paths)) != len(paths) or not all(x.is_file() for x in paths):
                raise ValueError("Missing or duplicate image in selected study")
            findings, impression = r['Findings'].strip(), r['Impression'].strip()
            if any(v.lower() in {"", "nan", "none", "null"} for v in (findings, impression)):
                raise ValueError("Missing report text")
            self.rows.append(dict(findings=findings, impression=impression, images=paths))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def make_prompt(findings, paths, mode, max_images):
    """Shared train/inference template. No argument can supply the target Impression."""
    if mode not in ("text","image","both"):
        raise ValueError(mode)
    selected = [] if mode == "text" else sorted(paths)[:max_images]
    if mode != "text" and not selected:
        raise ValueError("No radiographs for visual input")
    content = [{"type":"image"} for _ in selected]
    prompt = "Generate the radiology impression. Return only the impression."
    if mode != "image":
        prompt += "\n\nFindings: " + findings
    content.append({"type":"text", "text":prompt})
    return [{"role":"user","content":content}], selected


def open_images(paths):
    from PIL import Image
    images = []
    for path in paths:
        with Image.open(path) as im:
            images.append(im.convert("RGB"))
    return images


class Collator:
    def __init__(self, processor, args):
        self.processor = processor
        self.args = args

    def __call__(self, examples):
        # Microbatch size 1: avoids padding and variable image-count batching.
        assert len(examples) == 1
        row = examples[0]
        import torch
        messages, paths = make_prompt(row['findings'], row['images'], self.args.mode, self.args.max_images)
        images = open_images(paths)
        prefix = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        full = self.processor.apply_chat_template(
            messages + [{'role': 'assistant', 'content': [{'type': 'text', 'text': row['impression']}]}],
            tokenize=False, add_generation_prompt=False)
        kwargs = {'images': images} if images else {}
        try:
            inputs = self.processor(text=[full], return_tensors='pt', **kwargs)
            prompt_inputs = self.processor(text=[prefix], return_tensors='pt', **kwargs)
        finally:
            for im in images:
                im.close()
        ids = inputs['input_ids']
        prefix_ids = prompt_inputs['input_ids']
        n = prefix_ids.shape[1]
        assert ids.shape[1] > n and torch.equal(ids[:, :n], prefix_ids), 'Prompt token boundary mismatch'
        labels = ids.clone()
        labels[:, :n] = -100
        labels[inputs['attention_mask'] == 0] = -100
        assert (labels != -100).any(), 'No supervised tokens'
        inputs['labels'] = labels
        return dict(inputs)


def main():
    a = args_parser()
    if not __debug__:
        raise RuntimeError("Run without -O so training checks remain active")
    root, meta = a.root, a.meta
    manifest = load_manifest(a)
    key = SPLITS[a.data_percent]
    records = manifest[key]
    train = Studies(records, meta / "train_metadata.csv", root)
    val = Studies(manifest["validation"], meta / "valid_metadata.csv", root) if a.eval else None
    if a.check_only:
        print("Manifest OK", key, len(train), "test SHA256", digest(manifest["test"]))
        return
    import torch
    from transformers import (AutoProcessor, Qwen2_5_VLForConditionalGeneration,
                              Trainer, TrainingArguments, set_seed)
    from peft import LoraConfig, get_peft_model
    a.backend = backend()
    set_seed(a.seed)
    a.optim = "adamw_torch"
    a.base_model = MODEL
    a.train_manifest_sha256 = digest(records)
    a.test_manifest_sha256 = digest(manifest["test"])
    a.target = "Impression"
    run = (Path(a.resume_from_checkpoint).resolve().parent if a.resume_from_checkpoint else
           a.runs / (datetime.now().strftime('%Y%m%d-%H%M%S') + f'-{a.mode}-{a.data_percent}pct-seed{a.seed}'))
    run.mkdir(parents=True, exist_ok=bool(a.resume_from_checkpoint))
    config_file = run / "run_config.json"
    if a.resume_from_checkpoint:
        saved = json.loads(config_file.read_text())
        for k in ("mode","data_percent","seed","train_manifest_sha256","test_manifest_sha256","target",
                  "lora_r","lora_alpha","learning_rate","warmup_ratio","gradient_accumulation_steps",
                  "max_images","visual_tokens","max_steps"):
            if saved.get(k) != vars(a)[k]:
                raise ValueError(f"Resume configuration mismatch for {k}")
    else:
        config_file.write_text(json.dumps(vars(a), default=str, indent=2), encoding="utf-8")
    print(f'Mode={a.mode}, train={len(train)}, output={run}', flush=True)
    print(f'Max study images in training: {max(len(r["images"]) for r in train.rows)}; image cap={a.max_images}', flush=True)
    processor = AutoProcessor.from_pretrained(MODEL, min_pixels=4*28*28, max_pixels=a.visual_tokens*28*28)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation='sdpa')
    model.config.use_cache = False
    targets = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)
               and 'language_model' in n.split('.') and n.split('.')[-1] in
               {'q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'}]
    mergers = [n for n, _ in model.named_modules() if n.endswith('visual.merger')]
    assert targets, 'No language model LoRA targets found'
    assert len(mergers) == 1, f'Unexpected visual merger modules: {mergers}'
    print(f'Language LoRA targets: {len(targets)}; visual merger: {mergers[0]}', flush=True)
    model = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha,
        target_modules=targets, modules_to_save=mergers if a.mode != 'text' else None,
        bias='none', task_type='CAUSAL_LM'))
    model.print_trainable_parameters()
    names = [n for n,p in model.named_parameters() if p.requires_grad]
    assert any('lora_' in n for n in names)
    assert all('lora_' in n or ('visual.merger' in n and 'modules_to_save' in n) for n in names), 'Unexpected trainable parameters'
    assert any('visual.merger' in n for n in names) == (a.mode != 'text'), 'Merger freeze mismatch'
    collator = Collator(processor, a)
    # Exercise the longest-image-count example before training; print shapes only.
    probe = max(train.rows, key=lambda r: (min(len(r['images']), a.max_images), len(r['findings']) + len(r['impression'])))
    batch = collator([probe])
    print('Preflight batch:', {k: tuple(v.shape) for k,v in batch.items()}, flush=True)
    print('Supervised tokens:', int((batch['labels'] != -100).sum()), flush=True)
    if a.mode != 'text':
        assert 'pixel_values' in batch and 'image_grid_thw' in batch
    del batch
    config = TrainingArguments(output_dir=str(run), per_device_train_batch_size=1,
        per_device_eval_batch_size=1, gradient_accumulation_steps=a.gradient_accumulation_steps,
        num_train_epochs=1, max_steps=a.max_steps, learning_rate=a.learning_rate,
        warmup_ratio=a.warmup_ratio, lr_scheduler_type='cosine', bf16=True, fp16=False,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant':False},
        optim=a.optim, logging_steps=1, save_steps=a.save_steps, save_total_limit=3,
        eval_strategy='epoch' if a.eval else 'no', prediction_loss_only=True,
        remove_unused_columns=False, dataloader_num_workers=0, report_to='none', seed=a.seed,
        data_seed=a.seed, max_grad_norm=1.0)
    trainer = Trainer(model=model, args=config, train_dataset=train, eval_dataset=val,
                      data_collator=collator, processing_class=processor)
    if trainer.args.device.type != a.backend:
        raise RuntimeError(f"Unexpected training device: {trainer.args.device}")
    if a.backend == "cuda":
        torch.cuda.reset_peak_memory_stats()
    result = trainer.train(resume_from_checkpoint=a.resume_from_checkpoint)
    trainer.save_model(str(run))
    processor.save_pretrained(str(run))
    metrics = dict(result.metrics)
    metrics["backend"] = a.backend
    metrics["validation"] = [x for x in trainer.state.log_history if "eval_loss" in x]
    if a.backend == "cuda":
        metrics['peak_allocated_gib'] = torch.cuda.max_memory_allocated()/2**30
        metrics['peak_reserved_gib'] = torch.cuda.max_memory_reserved()/2**30
    (run / 'train_metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(json.dumps(metrics, indent=2), flush=True)
    print('TRAINING COMPLETE', flush=True)


if __name__ == '__main__':
    main()
