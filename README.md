# Bangla Sentiment with a Fine-Tuned Qwen2.5-0.5B

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white) ![Unsloth](https://img.shields.io/badge/Unsloth-LoRA-0e7490) ![Model](https://img.shields.io/badge/Qwen2.5--0.5B-Instruct-334155) ![Kaggle](https://img.shields.io/badge/Kaggle-notebook-20BEFF?logo=kaggle&logoColor=white)

LoRA fine-tune of `Qwen2.5-0.5B-Instruct` for three-class Bangla sentiment (positive, negative, neutral) on the [SentiGOLD](https://huggingface.co/datasets/SayedShaun/sentigold) dataset, trained with [Unsloth](https://github.com/unslothai/unsloth).

**Why a 0.5B model:** Bangla is under-served by small open models. The question here is whether a cheap LoRA pass (rank 4, two attention projections) is enough to teach a tiny instruction model a Bangla classification task.

- Full training run: [Kaggle notebook](https://www.kaggle.com/code/joy11117/finetune-qwen)
- Data exploration: [5K Bangla corpus notebook](https://www.kaggle.com/code/joy11117/5k-bangla-corpus-data)

## Quick start

```bash
git clone https://github.com/joypciu/llm_finetune_bangla
cd llm_finetune_bangla
pip install -r requirements.txt

python scripts/prepare_data.py   # SentiGOLD -> instruction pairs
python scripts/finetune.py       # LoRA fine-tune
```

A GPU is recommended. CPU training works for the default 500-sample run with 8 GB of RAM.

## Setup

| Setting | Value |
| --- | --- |
| Base model | `unsloth/Qwen2.5-0.5B-Instruct` |
| Method | LoRA, rank 4, on `q_proj` and `v_proj` |
| Max sequence length | 384 tokens |
| Batch size | 2, with gradient accumulation |
| Learning rate | 1e-4 |
| Epochs | 2 |
| Training samples | 500 by default (`SAMPLE_SIZE` in `scripts/finetune.py`) |

SentiGOLD's five polarity tags are folded into three classes: `WP`/`SP` → positive, `WN`/`SN` → negative, `NU` → neutral. Small samples are in `data/` as JSONL and CSV.

## Status

- Data preparation and fine-tuning are complete and run end to end.
- `scripts/infer.py` is still a stub, and there is no held-out evaluation in this repo yet. The default run uses 500 samples to keep it fast, so treat it as a working pipeline, not a benchmark.

## Layout

```text
data/                 SentiGOLD samples (JSONL, CSV)
scripts/prepare_data.py   load, map labels, format instruction pairs
scripts/finetune.py       Unsloth + LoRA training, with memory cleanup and a partial save on interrupt
scripts/infer.py          inference (to do)
```

`finetune.py` also patches a known MLX detection issue on Apple Silicon and falls back to plain loading if the Unsloth path fails.

## Acknowledgments

SentiGOLD dataset authors, the Qwen team, and Unsloth.
