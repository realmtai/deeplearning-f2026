# Model Cache Clean-up

External model files downloaded while running `basics/run_radeval.py` and
`basics/qwen_basic.py`, where they are stored, and how to remove them when the
project finishes.

## 1. `basics/run_radeval.py` — RadGraph-XL scorer

| Item | Path | Size | What it is |
|---|---|---:|---|
| **Weight file** | `~/Library/Caches/radgraph/0.1.18/radgraph-xl/weights.th` | 466,277,406 B (466 MB) | PyTorch weights of the **RadGraph-XL** scorer model (Stanford AIMI), used by radeval's `radgraph` metric to score clinical reports |
| Download archive | `~/Library/Caches/radgraph/0.1.18/blobs/33/33e7384db28a5332c6802a9bba5740578370d3a0210e0cb54ccda7dfac36db49` | 416,179,571 B (416 MB) | `radgraph-xl.tar.gz` as downloaded from Hugging Face repo `StanfordAIMI/RRG_scorers`; kept in cache (same weights + config + vocabulary, uncompressed form is `radgraph-xl/`) |
| Config | `~/Library/Caches/radgraph/0.1.18/radgraph-xl/config.json` | 3,719 B | Model config (not a weight) |
| Vocab labels | `~/Library/Caches/radgraph/0.1.18/radgraph-xl/vocabulary/` | ~0.4 KB | NER/relation label files (not weights) |
| HF metadata | `~/Library/Caches/radgraph/0.1.18/models--StanfordAIMI--RRG_scorers/`, `.locks/`, `CACHEDIR.TAG` | ~1 KB | Cache bookkeeping (not weights) |

- **Logical folder containing everything:** `~/Library/Caches/radgraph/0.1.18/` — **842 MB total**
- Downloaded on first run of the `radgraph` metric; skipped on later runs.

## 2. `basics/qwen_basic.py` — Qwen2.5-VL-3B-Instruct

`transformers.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")` uses the Hugging Face cache with a **shared blob store**: small config/tokenizer files live in the per-model folder (as symlinks), while the large weight files live once in `~/.cache/huggingface/hub/blobs/`.

| Item | Path | Size | What it is |
|---|---|---:|---|
| **Weight file (shard 1/2)** | `~/.cache/huggingface/hub/blobs/d8/d8cd65a1c446dc687c9b7f80caf1a2ce5f859f301e17c25cb73347def030f639` | 3,982,649,232 B (3.98 GB) | `model-00001-of-00002.safetensors` — weights of **Qwen2.5-VL-3B-Instruct** (vision-language model used for image description) |
| **Weight file (shard 2/2)** | `~/.cache/huggingface/hub/blobs/1a/1a46f4b515d44f2f64afef11a2999df3ed3317083572a17b3a5256f35ca68ccf` | 3,526,688,744 B (3.53 GB) | `model-00002-of-00002.safetensors` — second half of the same model's weights |
| Model folder (symlinks + tokenizer/config) | `~/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct/` | 11 MB | `config.json`, tokenizer/processor files, and symlinks to the weight shards above (the `model-*-of-*.safetensors` names point into the shared blob store) |

- **Logical folders containing everything:**
  - weights: `~/.cache/huggingface/hub/blobs/` — **7.0 GB total** (currently holds *only* the two Qwen shards)
  - model metadata: `~/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct/`
- Total for this script: **~7.5 GB of weights + 11 MB of metadata**.

## 3. Clean-up commands

```bash
# run_radeval.py (842 MB)
rm -rf ~/Library/Caches/radgraph

# qwen_basic.py (~7.0 GB weights + 11 MB metadata)
rm -rf ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct
rm -rf ~/.cache/huggingface/hub/blobs
```

## Notes

- Re-running either script after clean-up will **re-download** the models
  (~842 MB + ~7.5 GB) on first use.
- `~/.cache/huggingface/hub/blobs/` is a *shared* store. It currently contains
  only the two Qwen weight shards, so removing the whole directory is safe.
  Re-check before deleting if more HF models are cached later:
  `du -sh ~/.cache/huggingface/hub/models--* ~/.cache/huggingface/hub/blobs`.
- Unrelated to these two scripts, left untouched: `models--microsoft--BiomedVLP-CXR-BERT-general`
  (244 KB), `models--minishlab--potion-base-4M` (15 MB), and
  `models--zimengxiong--hunyuan3d-mlx-*` (metadata only) in
  `~/.cache/huggingface/hub/`.
