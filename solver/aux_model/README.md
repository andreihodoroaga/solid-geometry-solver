# Aux Construction Model

A small LoRA adapter on `Qwen/Qwen2.5-Math-1.5B-Instruct` that predicts the
auxiliary constructions a problem needs before the synthetic solver attempts
it. Trains and runs locally via [mlx-lm](https://github.com/ml-explore/mlx-lm)
on Apple Silicon.

## Setup

The training and eval scripts shell out to `python -m mlx_lm lora`, so the
interpreter you use must have `mlx-lm` installed. The repo previously assumed
`/tmp/finetune_venv/`; recreate one anywhere:

```bash
python3 -m venv /tmp/finetune_venv
/tmp/finetune_venv/bin/pip install --upgrade pip
/tmp/finetune_venv/bin/pip install mlx-lm
```

All commands below use that venv's Python. Substitute your own path if
different.

## Data

Source: `dataset/problems_and_solutions.json` (preferred) or
`dataset/problems_and_aux_constructions.json` (fallback). Entries must carry an
`aux_constructions` field.

To regenerate the train/valid/test JSONL splits in this directory:

```bash
/tmp/finetune_venv/bin/python -m solver.aux_model.data
```

Writes `train.jsonl`, `valid.jsonl`, `test.jsonl`, `data_stats.json`. The split
is 160 train / 40 test, with 4× vertex-relabel augmentation on the training
side (final 800 train rows). Train scripts auto-call this if the splits are
missing.

## Train

```bash
/tmp/finetune_venv/bin/python -m solver.aux_model.train
```

Flags (all optional): `--epochs 5`, `--batch-size 4`, `--rank 8`, `--alpha 16`,
`--learning-rate 1e-4`, `--seed 42`. Early-stops when validation loss
plateaus for 2 epochs.

Outputs:
- `adapter/` — latest checkpoint.
- `best_adapter/` — best-validation-loss checkpoint, used by eval.
- `training_metrics.json` — final metrics + per-epoch losses.
- `train_epoch_*.log` — raw `mlx-lm lora` stdout per epoch.
- `samples_epoch_*.json` — generation samples on a held-out prompt per epoch.

## Evaluate

```bash
/tmp/finetune_venv/bin/python -m solver.aux_model.eval
```

Runs four evaluations on the 40-row test set:

1. **Structural F1** of the fine-tuned LoRA against held-out predictions
   (loose match on keyword + point set, plus exact-match recall).
2. **Structural F1** of the base model (no adapter).
3. **Downstream proof success** — for each problem in
   `dataset/formalizations_OLM.json`, replace its hidden auxiliary
   constructions with the model's predictions and run the synthetic solver.
   Counts how many still prove. Done once with the fine-tuned LoRA and once
   with the base model.

Outputs `results.json` (full triples for spot-checking) and prints a summary
line for each of the four runs plus training-time/peak-memory.

## Current results

From the most recent training run (see `training_metrics.json`):

| Model | Structural F1 | Exact-match recall | Downstream proof success |
|-------|---------------|--------------------|--------------------------|
| Fine-tuned LoRA | 0.57 | 0.15 | 8/10 |
| Base Qwen | 0.05 | 0.00 | 5/10 |

Training: 4 epochs in 528s, peak 4.75 GB, best val loss 0.794 (epoch 2).
