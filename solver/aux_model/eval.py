from __future__ import annotations

import gc
import json
import os
import re
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

from .data import DATASET_PATH, OUT_DIR, SYSTEM_PROMPT, prepare, problem_text
from .train import ADAPTER_DIR, BASE_MODEL, BEST_ADAPTER_DIR, TRAINING_LOG


ROOT = Path(__file__).resolve().parents[2]
FORMALIZATIONS_PATH = ROOT / "dataset" / "formalizations_OLM.json"
RESULTS_PATH = OUT_DIR / "results.json"
DOWNSTREAM_DIR = OUT_DIR / "downstream"
HIDDEN_AUX_KINDS = {"auxiliary", "segment_extension"}

KEYWORDS = {
    "midpoint",
    "foot",
    "perpendicular",
    "projection",
    "intersection",
    "extension",
    "extend",
    "symmetric",
    "reflection",
}
POINT_RE = re.compile(r"(?<![a-z])([A-Z](?:'{1,2})?)(?![a-z])")


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def keyword_set(text: str) -> set[str]:
    norm = normalize_text(text)
    found = {kw for kw in KEYWORDS if kw in norm}
    if "projection" in found:
        found.add("foot")
    if "extend" in found:
        found.add("extension")
    return found


def point_set(text: str) -> set[str]:
    return set(POINT_RE.findall(text))


def loose_match(predicted: str, target: str) -> bool:
    if normalize_text(predicted) == normalize_text(target):
        return True
    shared_keywords = keyword_set(predicted) & keyword_set(target)
    shared_points = point_set(predicted) & point_set(target)
    return bool(shared_keywords and shared_points)


def parse_aux_array(raw: str) -> list[str]:
    raw = raw.strip()
    decoder = json.JSONDecoder()
    for idx, char in enumerate(raw):
        if char != "[":
            continue
        try:
            parsed, _ = decoder.raw_decode(raw[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]

    lines = []
    for line in raw.splitlines():
        cleaned = line.strip(" -\t0123456789.)")
        if cleaned:
            lines.append(cleaned)
    return lines


def exact_recall(predicted: list[str], target: list[str]) -> tuple[int, int]:
    pred_norm = {normalize_text(p) for p in predicted}
    hits = sum(1 for item in target if normalize_text(item) in pred_norm)
    return hits, len(target)


def structural_counts(predicted: list[str], target: list[str]) -> tuple[int, int, int]:
    matched_targets: set[int] = set()
    true_positive = 0
    for pred in predicted:
        for idx, item in enumerate(target):
            if idx in matched_targets:
                continue
            if loose_match(pred, item):
                matched_targets.add(idx)
                true_positive += 1
                break
    false_positive = max(0, len(predicted) - true_positive)
    false_negative = max(0, len(target) - true_positive)
    return true_positive, false_positive, false_negative


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def target_aux(record: dict) -> list[str]:
    return json.loads(record["messages"][2]["content"])


def load_model(model_name: str, adapter_path: Path | None):
    from mlx_lm import load

    kwargs = {"tokenizer_config": {"trust_remote_code": True}}
    if adapter_path is not None:
        kwargs["adapter_path"] = str(adapter_path)
    return load(model_name, **kwargs)


def predict_with_loaded(model: Any, tokenizer: Any, prompt_text: str, max_tokens: int) -> str:
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt_text},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        return_dict=False,
    )
    return generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=max_tokens,
        sampler=make_sampler(0.0),
        verbose=False,
    ).strip()


def release_model() -> None:
    gc.collect()
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception:
        pass


def evaluate_structural(
    *,
    model_name: str,
    adapter_path: Path | None,
    label: str,
    max_tokens: int = 192,
) -> dict:
    if not (OUT_DIR / "test.jsonl").exists():
        prepare()

    test_records = load_jsonl(OUT_DIR / "test.jsonl")
    model, tokenizer = load_model(model_name, adapter_path)
    examples = []
    totals = {"tp": 0, "fp": 0, "fn": 0, "exact_hits": 0, "exact_total": 0}

    started = time.perf_counter()
    for record in test_records:
        prompt = record["messages"][1]["content"]
        expected = target_aux(record)
        raw = predict_with_loaded(model, tokenizer, prompt, max_tokens)
        predicted = parse_aux_array(raw)
        tp, fp, fn = structural_counts(predicted, expected)
        exact_hits, exact_total = exact_recall(predicted, expected)
        totals["tp"] += tp
        totals["fp"] += fp
        totals["fn"] += fn
        totals["exact_hits"] += exact_hits
        totals["exact_total"] += exact_total
        if len(examples) < 5:
            examples.append(
                {
                    "input": prompt,
                    "predicted": predicted,
                    "raw_prediction": raw,
                    "ground_truth": expected,
                }
            )

    elapsed = time.perf_counter() - started
    del model, tokenizer
    release_model()

    precision = totals["tp"] / (totals["tp"] + totals["fp"]) if totals["tp"] + totals["fp"] else 1.0
    recall = totals["tp"] / (totals["tp"] + totals["fn"]) if totals["tp"] + totals["fn"] else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    exact = totals["exact_hits"] / totals["exact_total"] if totals["exact_total"] else 1.0
    return {
        "label": label,
        "examples": len(test_records),
        "structural_precision": precision,
        "structural_recall": recall,
        "structural_f1": f1,
        "exact_match_recall": exact,
        "counts": totals,
        "seconds": elapsed,
        "example_triples": examples,
    }


def construction_sentence(construction: dict) -> str:
    if construction.get("kind") == "segment_extension":
        a, b = construction["from_segment"]
        point = construction["point"]
        length = construction.get("extension_length", "the given length")
        return f"Extend segment {a}{b} beyond {b} to {point} with {b}{point} = {length}."
    return construction.get("definition", "")


def hidden_aux(problem: dict) -> list[dict]:
    return [
        c
        for c in problem.get("constructions", [])
        if c.get("kind") in HIDDEN_AUX_KINDS
    ]


def parse_predicted_to_structured(predicted: list[str], hidden: list[dict]) -> list[dict]:
    matched: list[dict] = []
    used: set[int] = set()
    hidden_sentences = [construction_sentence(c) for c in hidden]
    for pred in predicted:
        for idx, sentence in enumerate(hidden_sentences):
            if idx in used:
                continue
            if loose_match(pred, sentence):
                used.add(idx)
                matched.append(deepcopy(hidden[idx]))
                break
    return matched


def problem_statement_by_id() -> dict[int, dict]:
    data = json.loads(DATASET_PATH.read_text())
    return {int(e["id"]): e for e in data}


def downstream_eval(
    *,
    model_name: str,
    adapter_path: Path | None,
    label: str,
    max_tokens: int = 192,
) -> dict:
    from solver.adapter import solve

    DOWNSTREAM_DIR.mkdir(parents=True, exist_ok=True)
    formalizations = json.loads(FORMALIZATIONS_PATH.read_text())
    statements = problem_statement_by_id()
    proved_ids = [p["problem_id"] for p in formalizations if p["problem_id"] != 6]

    model, tokenizer = load_model(model_name, adapter_path)
    results = []
    started = time.perf_counter()
    for problem in formalizations:
        pid = problem["problem_id"]
        if pid not in proved_ids:
            continue
        statement = statements.get(pid)
        if statement is None:
            continue
        prompt = problem_text(statement)
        raw = predict_with_loaded(model, tokenizer, prompt, max_tokens)
        predicted = parse_aux_array(raw)
        hidden = hidden_aux(problem)
        parsed = parse_predicted_to_structured(predicted, hidden)

        modified_all = deepcopy(formalizations)
        for candidate in modified_all:
            if candidate["problem_id"] != pid:
                continue
            kept = [
                c
                for c in candidate.get("constructions", [])
                if c.get("kind") not in HIDDEN_AUX_KINDS
            ]
            candidate["constructions"] = kept + parsed
            break

        path = DOWNSTREAM_DIR / f"{label}_problem_{pid}.json"
        path.write_text(json.dumps(modified_all, indent=2, ensure_ascii=False))
        try:
            solved = solve(path, pid, verbose=False)["proved"]
        except Exception as exc:
            solved = False
            error = str(exc)
        else:
            error = None

        results.append(
            {
                "problem_id": pid,
                "proved": solved,
                "hidden_aux_count": len(hidden),
                "parsed_aux_count": len(parsed),
                "predicted": predicted,
                "raw_prediction": raw,
                "error": error,
            }
        )

    elapsed = time.perf_counter() - started
    del model, tokenizer
    release_model()
    proved = sum(1 for r in results if r["proved"])
    return {
        "label": label,
        "proved": proved,
        "total": len(results),
        "seconds": elapsed,
        "results": results,
    }


def load_training_metrics() -> dict:
    if TRAINING_LOG.exists():
        return json.loads(TRAINING_LOG.read_text())
    return {}


def adapter_for_eval() -> Path:
    if BEST_ADAPTER_DIR.exists():
        return BEST_ADAPTER_DIR
    if ADAPTER_DIR.exists():
        return ADAPTER_DIR
    raise FileNotFoundError(
        f"No adapter found under {OUT_DIR}. Run /tmp/finetune_venv/bin/python -m solver.aux_model.train first."
    )


def main() -> int:
    adapter_path = adapter_for_eval()
    training = load_training_metrics()
    fine = evaluate_structural(
        model_name=training.get("model", BASE_MODEL),
        adapter_path=adapter_path,
        label="fine_tuned",
    )
    base = evaluate_structural(
        model_name=BASE_MODEL,
        adapter_path=None,
        label="base",
    )
    fine_downstream = downstream_eval(
        model_name=training.get("model", BASE_MODEL),
        adapter_path=adapter_path,
        label="fine_tuned",
    )
    base_downstream = downstream_eval(
        model_name=BASE_MODEL,
        adapter_path=None,
        label="base",
    )

    results = {
        "fine_tuned": fine,
        "base": base,
        "downstream_fine_tuned": fine_downstream,
        "downstream_base": base_downstream,
        "training": training,
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False))

    print(f"Structural F1 on test set (fine-tuned model): {fine['structural_f1']:.2f}")
    print(f"Structural F1 on test set (base model): {base['structural_f1']:.2f}")
    print(
        "Downstream proof success (fine-tuned model): "
        f"{fine_downstream['proved']}/{fine_downstream['total']}"
    )
    print(
        "Downstream proof success (base model): "
        f"{base_downstream['proved']}/{base_downstream['total']}"
    )
    print(
        "Training time, total tokens, peak memory: "
        f"{training.get('training_time_seconds', 0):.1f}s, "
        f"{training.get('total_tokens', 0)}, "
        f"{training.get('peak_memory_gb', 0):.2f} GB"
    )
    if fine["structural_f1"] < 0.3:
        print("WARNING: fine-tuned structural F1 is below 0.30; inspect data format and target representation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
