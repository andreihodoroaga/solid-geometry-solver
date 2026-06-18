from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .data import OUT_DIR, SYSTEM_PROMPT, prepare, problem_text


BASE_MODEL = "Qwen/Qwen2.5-Math-1.5B-Instruct"
ADAPTER_DIR = OUT_DIR / "adapter"
BEST_ADAPTER_DIR = OUT_DIR / "best_adapter"
TRAINING_LOG = OUT_DIR / "training_metrics.json"

VAL_RE = re.compile(r"Val loss ([0-9.]+)")
TRAIN_RE = re.compile(
    r"Train loss ([0-9.]+).*?Trained Tokens ([0-9]+).*?Peak mem ([0-9.]+) GB"
)


def write_config(path: Path, *, model: str, steps: int, args: argparse.Namespace) -> None:
    keys = "\n      - self_attn.q_proj\n      - self_attn.v_proj"
    path.write_text(
        f"""model: {model}
train: true
fine_tune_type: lora
optimizer: adamw
data: {OUT_DIR}
seed: {args.seed}
num_layers: -1
batch_size: {args.batch_size}
iters: {steps}
val_batches: -1
learning_rate: {args.learning_rate}
steps_per_report: {max(1, steps // 4)}
steps_per_eval: {steps}
save_every: {steps}
test: false
max_seq_length: {args.max_seq_length}
grad_checkpoint: true
mask_prompt: true
adapter_path: {ADAPTER_DIR}
lora_parameters:
  rank: {args.rank}
  scale: {args.alpha}
  dropout: {args.dropout}
  keys:{keys}
lr_schedule:
  name: cosine_decay
  arguments: [{args.learning_rate}, {steps}, {args.learning_rate * 0.1}]
""",
    )


def run_epoch(
    *,
    epoch: int,
    steps: int,
    config_path: Path,
    resume_adapter: Path | None,
) -> tuple[str, dict]:
    cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "lora",
        "--config",
        str(config_path),
    ]
    if resume_adapter is not None:
        cmd.extend(["--resume-adapter-file", str(resume_adapter)])

    env = {**os.environ, "TOKENIZERS_PARALLELISM": "true"}
    started = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=OUT_DIR.parents[1],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    elapsed = time.perf_counter() - started
    log = proc.stdout
    (OUT_DIR / f"train_epoch_{epoch}.log").write_text(log)
    if proc.returncode != 0:
        raise RuntimeError(f"mlx-lm LoRA epoch {epoch} failed:\n{log[-4000:]}")

    val_losses = [float(x) for x in VAL_RE.findall(log)]
    train_matches = TRAIN_RE.findall(log)
    last_train = train_matches[-1] if train_matches else None
    metrics = {
        "epoch": epoch,
        "steps": steps,
        "seconds": elapsed,
        "val_loss": val_losses[-1] if val_losses else None,
        "train_loss": float(last_train[0]) if last_train else None,
        "trained_tokens": int(last_train[1]) if last_train else 0,
        "peak_memory_gb": float(last_train[2]) if last_train else None,
    }
    return log, metrics


def load_test_examples(limit: int = 3) -> list[dict]:
    examples = []
    with (OUT_DIR / "test.jsonl").open() as fh:
        for line in fh:
            examples.append(json.loads(line))
            if len(examples) == limit:
                break
    return examples


def sample_completion(model: str, adapter: Path, user_prompt: str, max_tokens: int) -> str:
    cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "generate",
        "--model",
        model,
        "--adapter-path",
        str(adapter),
        "--system-prompt",
        SYSTEM_PROMPT,
        "--prompt",
        user_prompt,
        "--max-tokens",
        str(max_tokens),
        "--temp",
        "0.0",
        "--seed",
        "42",
        "--verbose",
        "False",
    ]
    proc = subprocess.run(
        cmd,
        cwd=OUT_DIR.parents[1],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    return proc.stdout.strip()


def write_epoch_samples(model: str, epoch: int, max_tokens: int) -> None:
    samples = []
    for record in load_test_examples():
        messages = record["messages"]
        user = messages[1]["content"]
        target = messages[2]["content"]
        samples.append(
            {
                "input": user,
                "predicted": sample_completion(model, ADAPTER_DIR, user, max_tokens),
                "ground_truth": json.loads(target),
            }
        )
    (OUT_DIR / f"samples_epoch_{epoch}.json").write_text(
        json.dumps(samples, indent=2, ensure_ascii=False)
    )


def train(args: argparse.Namespace) -> dict:
    data_stats = prepare(seed=args.seed, augmentation_factor=args.augmentation_factor)
    steps_per_epoch = math.ceil(data_stats["train_examples"] / args.batch_size)
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    config_path = OUT_DIR / "lora_config.yaml"
    write_config(config_path, model=args.model, steps=steps_per_epoch, args=args)

    history = []
    best_val = float("inf")
    plateau_epochs = 0
    started = time.perf_counter()
    resume = None

    for epoch in range(1, args.epochs + 1):
        _, metrics = run_epoch(
            epoch=epoch,
            steps=steps_per_epoch,
            config_path=config_path,
            resume_adapter=resume,
        )
        history.append(metrics)
        val_loss = metrics["val_loss"]
        if val_loss is not None and val_loss < best_val:
            best_val = val_loss
            plateau_epochs = 0
            if BEST_ADAPTER_DIR.exists():
                shutil.rmtree(BEST_ADAPTER_DIR)
            shutil.copytree(ADAPTER_DIR, BEST_ADAPTER_DIR)
        else:
            plateau_epochs += 1

        if not args.skip_samples:
            write_epoch_samples(args.model, epoch, args.sample_max_tokens)

        resume = ADAPTER_DIR / "adapters.safetensors"
        if plateau_epochs >= args.early_stop_patience:
            break

    total_seconds = time.perf_counter() - started
    total_tokens = sum(item.get("trained_tokens") or 0 for item in history)
    peak_memory = max(
        (item.get("peak_memory_gb") or 0.0 for item in history),
        default=0.0,
    )
    metrics = {
        "model": args.model,
        "lora_rank": args.rank,
        "lora_alpha": args.alpha,
        "lora_dropout": args.dropout,
        "target_modules": ["self_attn.q_proj", "self_attn.v_proj"],
        "batch_size": args.batch_size,
        "epochs_requested": args.epochs,
        "epochs_completed": len(history),
        "steps_per_epoch": steps_per_epoch,
        "best_val_loss": best_val if best_val < float("inf") else None,
        "training_time_seconds": total_seconds,
        "total_tokens": total_tokens,
        "peak_memory_gb": peak_memory,
        "data": data_stats,
        "history": history,
        "best_adapter_path": str(BEST_ADAPTER_DIR),
    }
    TRAINING_LOG.write_text(json.dumps(metrics, indent=2))
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--augmentation-factor", type=int, default=4)
    parser.add_argument("--early-stop-patience", type=int, default=2)
    parser.add_argument("--sample-max-tokens", type=int, default=192)
    parser.add_argument("--skip-samples", action="store_true")
    args = parser.parse_args()

    metrics = train(args)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
