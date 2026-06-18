from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT / "dataset" / "problems_and_solutions.json"
FALLBACK_DATASET_PATH = ROOT / "dataset" / "problems_and_aux_constructions.json"
OUT_DIR = Path(__file__).resolve().parent
SYSTEM_PROMPT = (
    "Predict the auxiliary constructions needed to solve this Romanian "
    "8th-grade solid geometry problem. Output a JSON array of natural-language "
    "sentences. Output [] if no aux needed."
)

POINT_RE = re.compile(r"(?<![a-z])([A-Z])('{0,2})(?![a-z])")
ARTICLE_A_RE = re.compile(r"\bA\b(?=\s+[a-z])")
REPLACEMENT_ALPHABETS = [
    "KLMNOPQRSTUVWXYZABCDEFGHIJ",
    "PQRSTUVWXYZABCDEFGHIJKLMNO",
    "UVWXYZABCDEFGHIJKLMNOPQRST",
    "FGHIJKLMNOPQRSTUVWXYZABCDE",
]


def load_labeled_examples() -> tuple[list[dict], Path]:
    data = json.loads(DATASET_PATH.read_text())
    labeled = [e for e in data if "aux_constructions" in e]
    if labeled:
        return labeled, DATASET_PATH

    fallback = json.loads(FALLBACK_DATASET_PATH.read_text())
    labeled = [e for e in fallback if "aux_constructions" in e]
    return labeled, FALLBACK_DATASET_PATH


def source_of(entry: dict) -> str:
    metadata = entry.get("metadata") or {}
    return metadata.get("source") or entry.get("source") or "unknown"


def problem_text(entry: dict) -> str:
    goal = entry.get("goal")
    problem = entry["problem"].strip()
    if goal and str(goal).strip() not in problem:
        return f"{problem}\n\nGoal: {goal}"
    return problem


def chat_record(problem: str, aux: list[str], metadata: dict | None = None) -> dict:
    record = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": problem},
            {
                "role": "assistant",
                "content": json.dumps(aux, ensure_ascii=False),
            },
        ]
    }
    if metadata:
        record["metadata"] = metadata
    return record


def stratified_split(entries: list[dict], seed: int = 42) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    groups: dict[str, list[dict]] = defaultdict(list)
    for entry in entries:
        groups[source_of(entry)].append(entry)

    train: list[dict] = []
    test: list[dict] = []
    for source, group in sorted(groups.items()):
        shuffled = list(group)
        rng.shuffle(shuffled)
        if len(shuffled) == 1:
            train.extend(shuffled)
            continue
        test_count = max(1, round(len(shuffled) * 0.2))
        test.extend(shuffled[:test_count])
        train.extend(shuffled[test_count:])

    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def point_letters(texts: Iterable[str]) -> list[str]:
    found = {
        match.group(1)
        for text in texts
        for match in POINT_RE.finditer(ARTICLE_A_RE.sub("", text))
    }
    return sorted(found)


def relabel_text(text: str, mapping: dict[str, str]) -> str:
    def replace(match: re.Match[str]) -> str:
        base, primes = match.groups()
        if base == "A" and not primes:
            before = text[:match.start()].rstrip()
            after = text[match.end():]
            if (not before or before[-1] in ".?!;:") and re.match(r"\s+[a-z]", after):
                return match.group(0)
        return mapping.get(base, base) + primes

    return POINT_RE.sub(replace, text)


def augmented_variants(entry: dict, count: int = 4) -> list[dict]:
    problem = problem_text(entry)
    aux = list(entry["aux_constructions"])
    labels = point_letters([problem, *aux])
    variants = []
    for alphabet in REPLACEMENT_ALPHABETS[:count]:
        mapping = {label: alphabet[i % len(alphabet)] for i, label in enumerate(labels)}
        variants.append(
            {
                **entry,
                "problem": relabel_text(problem, mapping),
                "goal": None,
                "aux_constructions": [relabel_text(a, mapping) for a in aux],
                "metadata": {
                    **(entry.get("metadata") or {}),
                    "augmentation": "vertex_relabel",
                    "mapping": mapping,
                    "source": source_of(entry),
                },
            }
        )
    return variants


def write_jsonl(path: Path, records: Iterable[dict]) -> int:
    count = 0
    with path.open("w") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def prepare(seed: int = 42, augmentation_factor: int = 4) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    labeled, source_path = load_labeled_examples()
    filtered = [e for e in labeled if isinstance(e.get("aux_constructions"), list)]
    train_base, test_base = stratified_split(filtered, seed=seed)

    train_entries = list(train_base)
    for entry in train_base:
        train_entries.extend(augmented_variants(entry, augmentation_factor))

    train_records = [
        chat_record(
            problem_text(entry),
            list(entry["aux_constructions"]),
            {
                "id": entry.get("id"),
                "source": source_of(entry),
                "split": "train",
                "augmentation": (entry.get("metadata") or {}).get("augmentation", "none"),
            },
        )
        for entry in train_entries
    ]
    test_records = [
        chat_record(
            problem_text(entry),
            list(entry["aux_constructions"]),
            {"id": entry.get("id"), "source": source_of(entry), "split": "test"},
        )
        for entry in test_base
    ]

    train_count = write_jsonl(OUT_DIR / "train.jsonl", train_records)
    test_count = write_jsonl(OUT_DIR / "test.jsonl", test_records)
    write_jsonl(OUT_DIR / "valid.jsonl", test_records)

    stats = {
        "seed": seed,
        "source_path": str(source_path.relative_to(ROOT)),
        "base_examples": len(filtered),
        "train_base_examples": len(train_base),
        "test_examples": len(test_base),
        "augmentation_factor": augmentation_factor,
        "train_examples": train_count,
        "valid_examples": test_count,
        "sources": sorted({source_of(e) for e in filtered}),
    }
    (OUT_DIR / "data_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--augmentation-factor", type=int, default=4)
    args = parser.parse_args()
    stats = prepare(seed=args.seed, augmentation_factor=args.augmentation_factor)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
