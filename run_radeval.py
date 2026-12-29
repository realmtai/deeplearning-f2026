"""Project 9 Impression inference and RadEval scoring. Keep clinical outputs private."""
import argparse
import csv
import gc
import hashlib
import json
import math
import random
import statistics
import sys
from pathlib import Path
from sft import (MODEL, TEST_SHA, Studies, backend, data_args, digest, load_manifest,
                 make_prompt, open_images)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    data_args(p)
    p.add_argument("adapter_dir", type=Path, help="One run folder, or a new folder for a baseline")
    p.add_argument("--stage", choices=["inference","scoring","both"], default="both")
    p.add_argument("--mode","--data_use","--data-use", type=lambda v: "both" if v=="all" else v,
                   choices=["text","image","both","mismatch"])
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--num_samples", type=int, default=100)
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--seed", type=int, default=42, help="Inference and swap seed, independent of training")
    p.add_argument("--check-only", action="store_true", help="Validate existing prediction file only")
    a = p.parse_args()
    a.adapter_dir = a.adapter_dir.expanduser().resolve()
    if not a.mode:
        cfg = a.adapter_dir / "run_config.json"
        if cfg.is_file() and not a.baseline:
            a.mode = json.loads(cfg.read_text())["mode"]
        else:
            p.error("Supply --mode for baselines and prediction-only folders")
    if a.mode not in ("text","image","both","mismatch") or (a.baseline and a.mode=="mismatch"):
        p.error("Invalid combination of mode and baseline")
    if not 1 <= a.num_samples <= 100 or a.max_new_tokens <= 0:
        p.error("Expected 1–100 samples and a positive token limit")
    suffix = "mismatch" if a.mode == "mismatch" else "full"
    if a.num_samples != 100:
        suffix += f"_smoke{a.num_samples}"
    a.output = f"predictions_{suffix}.json"
    a.state = a.adapter_dir / f"v7r1_scores_{suffix}.json"
    a.csv = a.adapter_dir / f"v7r1_scores_{suffix}.csv"
    return a


def donor_order(count, seed):
    order = list(range(count))
    random.Random(seed).shuffle(order)
    return dict(zip(order,order[1:]+order[:1]))


def inference(a):
    import torch
    from peft import PeftModel
    from safetensors import safe_open
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, set_seed
    device = backend()
    set_seed(a.seed)
    root, meta = a.root, a.meta
    records = load_manifest(a)["test"]
    test = Studies(records, meta/"test_metadata.csv", root)
    donors = donor_order(len(test), a.seed)
    folder = a.adapter_dir.resolve()
    mode = 'both' if a.mode == 'mismatch' else a.mode
    if a.baseline:
        assert a.mode != 'mismatch', 'Baseline mismatch not included in this design'
        if (folder / "adapter_config.json").exists():
            raise ValueError("Use a separate folder for each baseline")
        folder.mkdir(parents=True, exist_ok=True)
        processor_source = MODEL
        max_images, visual_tokens = 4, 512
    else:
        config = json.loads((folder / 'run_config.json').read_text(encoding='utf-8'))
        if config['mode'] != mode or config.get("target","Impression") != "Impression":
            raise ValueError("Adapter mode or target mismatch")
        if config.get("test_manifest_sha256",digest(records)) != digest(records):
            raise ValueError("Adapter and inference use different test sets")
        max_images, visual_tokens = config['max_images'], config['visual_tokens']
        if (max_images, visual_tokens) != (4, 512):
            raise ValueError("Adapter image settings differ from V7R1")
        with safe_open(str(folder / 'adapter_model.safetensors'), framework='pt', device='cpu') as f:
            keys = list(f.keys())
        assert any('lora_' in k for k in keys), 'Missing LoRA tensors'
        assert any('visual.merger' in k for k in keys) == (mode != 'text'), 'Merger checkpoint mismatch'
        processor_source = str(folder)
    output = folder / a.output
    if output.exists():
        raise SystemExit(f'Output exists: {output}; use --stage scoring or a different folder')
    partial = output.with_suffix('.partial.json')
    if partial.exists():
        raise SystemExit(f'Partial output exists: {partial}; preserve it and use a separate folder')
    processor = AutoProcessor.from_pretrained(processor_source, min_pixels=4*28*28, max_pixels=visual_tokens*28*28)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation='sdpa')
    if not a.baseline:
        model = PeftModel.from_pretrained(model, str(folder), is_trainable=False)
    model = model.to(device).eval()
    model.config.use_cache = True
    payload = dict(target="Impression", backend=device, base_model=MODEL, baseline=a.baseline, mode=a.mode, seed=a.seed,
                   max_images=max_images, visual_tokens=visual_tokens, max_new_tokens=a.max_new_tokens,
                   do_sample=False, num_samples=a.num_samples,
                   test_manifest_sha256=hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest(),
                   questions=[], references=[], predictions=[], image_donor_indices=[], generated_tokens=[], hit_token_limit=[])
    print(f'Mode={a.mode}, baseline={a.baseline}, samples={a.num_samples}', flush=True)
    for i in range(a.num_samples):
        row = test[i]
        donor = donors[i] if a.mode == 'mismatch' else i
        messages, paths = make_prompt(row["findings"], test[donor]["images"], mode, max_images)
        images = open_images(paths)
        prefix = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        try:
            inputs = processor(text=[prefix], return_tensors='pt', **({'images': images} if images else {}))
        finally:
            for im in images:
                im.close()
        inputs = inputs.to(device)
        if mode != 'text':
            assert 'pixel_values' in inputs and len(inputs['image_grid_thw']) == len(images)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=False, use_cache=True)
        new_ids = generated[:, inputs['input_ids'].shape[1]:]
        answer = processor.batch_decode(new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
        payload['questions'].append(f'test_index_{i:03d}')
        payload['references'].append(row['impression'])
        payload['predictions'].append(answer)
        payload['image_donor_indices'].append(donor if mode != 'text' else None)
        payload['generated_tokens'].append(int(new_ids.shape[1]))
        payload['hit_token_limit'].append(new_ids.shape[1] == a.max_new_tokens)
        tmp = partial.with_suffix('.tmp')
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
        tmp.replace(partial)
        print(f'{i+1}/{a.num_samples}: {new_ids.shape[1]} tokens; empty={not bool(answer)}', flush=True)
    partial.replace(output)
    print(f'INFERENCE COMPLETE: {output}', flush=True)
    print(f'Empty={sum(not x for x in payload["predictions"])}; token limit={sum(payload["hit_token_limit"])}', flush=True)


def read_predictions(a):
    raw = (a.adapter_dir / a.output).read_bytes()
    d = json.loads(raw.decode("utf-8-sig"))
    if d.get("target", "Impression") != "Impression" or d["base_model"] != MODEL:
        raise ValueError("Incompatible target or model")
    if not a.allow_other_test and d["test_manifest_sha256"] != TEST_SHA:
        raise ValueError("Unexpected test manifest")
    for key in ("mode","baseline","num_samples","seed","max_new_tokens"):
        if d[key] != getattr(a,key):
            raise ValueError(f"Prediction metadata mismatch: {key}")
    if d["do_sample"] or d["max_images"] != 4 or d["visual_tokens"] != 512:
        raise ValueError("Expected V7R1 deterministic decoding and image settings")
    n = a.num_samples
    for k in ("references","predictions","questions","image_donor_indices","generated_tokens","hit_token_limit"):
        if len(d[k]) != n:
            raise ValueError(f"Unexpected count in {k}")
    if not all(isinstance(x,str) and x.strip() for x in d["references"]+d["predictions"]):
        raise ValueError("Empty reference or prediction")
    donors = donor_order(100,a.seed)
    expected = [None if a.mode=="text" else donors[i] if a.mode=="mismatch" else i for i in range(n)]
    if d["image_donor_indices"] != expected or d["questions"] != [f"test_index_{i:03d}" for i in range(n)]:
        raise ValueError("Test order or donor mismatch")
    if any(d["hit_token_limit"]):
        print("Warning: at least one answer reached the generation limit",file=sys.stderr)
    if a.mode == "mismatch":
        paired = a.adapter_dir / a.output.replace("mismatch","full")
        if paired.exists():
            original = json.loads(paired.read_text(encoding="utf-8-sig"))
            if original["mode"] != "both" or any(original[k] != d[k] for k in
                    ("test_manifest_sha256","references","questions","seed","max_new_tokens")):
                raise ValueError("Matched and swapped runs are not paired")
    return d,hashlib.sha256(raw).hexdigest()


def save(path, state):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, allow_nan=False),encoding="utf-8")
    tmp.replace(path)


def vector(scores, count):
    values = [float(v) for v in scores]
    if len(values)!=count or not all(math.isfinite(v) for v in values):
        raise ValueError("Invalid per-study scores")
    return values


def write_csv(path, d, state):
    # Per-study columns and a final summary row, compatible with the old CSV layout.
    # Pooled F1 has no per-study value. Never average study-level F1s.
    metrics = state["metrics"]
    samples = state["per_sample"]
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index","question","reference","prediction",*metrics])
        for i, answer in enumerate(d["predictions"]):
            writer.writerow([i,d["questions"][i],d["references"][i],answer] +
                            [samples[k][i] if k in samples else "" for k in metrics])
        writer.writerow(["mean","","","",*metrics.values()])
    tmp.replace(path)


def scoring(a,d,sha):
    import torch
    from radeval import RadEval
    sys.modules.setdefault("RadEval",sys.modules["radeval"])
    n = len(d["references"])
    state = dict(prediction_sha256=sha, test_manifest_sha256=d["test_manifest_sha256"],
                 samples=n, mode=d["mode"], baseline=d["baseline"], metrics={}, per_sample={})
    if a.state.exists():
        state = json.loads(a.state.read_text())
        if state["prediction_sha256"] != sha:
            raise ValueError("Predictions changed. Preserve the prior scores and use a new folder.")
    elif a.csv.exists():
        raise FileExistsError(f"Preserve existing CSV before scoring: {a.csv}")
    metrics,samples = state["metrics"],state["per_sample"]
    for name,keys in (("rouge",["rouge1","rouge2","rougeL"]),
                      ("bertscore",["bertscore"]),
                      ("f1chexbert",["f1chexbert_all_micro_f1","f1chexbert_5_micro_f1"]),
                      ("green",["green"])):
        if all(k in metrics for k in keys):
            continue
        print("Scoring",name,flush=True)
        evaluator = RadEval(metrics=[name],per_sample=name!="f1chexbert",show_progress=True)
        if name=="green":
            scores = samples.setdefault("green",[])
            while len(scores)<n:
                i=len(scores)
                end=min(i+5,n)
                result=evaluator(refs=d["references"][i:end],hyps=d["predictions"][i:end])
                scores.extend(vector(result["green"],end-i))
                save(a.state,state)
                print(f"GREEN {len(scores)}/{n}",flush=True)
            metrics["green"]=statistics.mean(vector(scores,n))
        else:
            result=evaluator(refs=d["references"],hyps=d["predictions"])
            for k in keys:
                if name=="f1chexbert":
                    metrics[k]=float(result[k])
                else:
                    samples[k]=vector(result[k],n)
                    metrics[k]=statistics.mean(samples[k])
        save(a.state,state)
        del evaluator
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    write_csv(a.csv,d,state)
    print(json.dumps(metrics,indent=2),a.csv)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so adapter checks remain active")
    a=parse_args()
    if not a.check_only and a.stage in ("both","inference"):
        inference(a)
        gc.collect()
    d,sha=read_predictions(a)
    print("Validated",a.output,sha)
    if not a.check_only and a.stage in ("both","scoring"):
        scoring(a,d,sha)


if __name__=="__main__":
    main()
