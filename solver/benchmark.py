"""Benchmark the engine on the full OLM/OJM/ONM datasets.

Counts against the FULL problem sets (50/25/19), not just formalized ones —
problems without a formalization or that exception out are counted as failures,
so the score reflects end-to-end engine coverage.

Usage:
    python -m solver.benchmark            # run all three sets, print summary
    python -m solver.benchmark OLM        # run a single set
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .adapter import solve

ROOT = Path(__file__).resolve().parent.parent
DATASETS = {
    "OLM": ("dataset/formalizations_OLM.json", "dataset/problems_and_solutions_OLM.json"),
    "OJM": ("dataset/formalizations_OJM.json", "dataset/problems_and_solutions_OJM.json"),
    "ONM": ("dataset/formalizations_ONM.json", "dataset/problems_and_solutions_ONM.json"),
}


def _run(label: str, formalizations_rel: str, totals_rel: str) -> dict:
    fpath = ROOT / formalizations_rel
    spath = ROOT / totals_rel
    formalized = {e["problem_id"]: e for e in json.loads(fpath.read_text())}
    all_ids = sorted(p["id"] for p in json.loads(spath.read_text()))

    passed, stuck, unformalized, errored = [], [], [], []
    for pid in all_ids:
        if pid not in formalized:
            unformalized.append(pid)
            print(f"  {label} {pid}: NOT FORMALIZED")
            continue
        try:
            result = solve(fpath, pid, verbose=False)
        except Exception as e:
            errored.append((pid, f"{type(e).__name__}: {e}"))
            print(f"  {label} {pid}: EXC {type(e).__name__}: {e}")
            continue
        if result["proved"]:
            passed.append(pid)
            print(f"  {label} {pid}: PASS ({len(result['pruned_trace'])} steps)")
        else:
            reason = result.get("stuck_reason") or "unknown"
            stuck.append((pid, reason))
            print(f"  {label} {pid}: STUCK ({reason})")
    return {
        "label": label,
        "total": len(all_ids),
        "passed": passed,
        "stuck": stuck,
        "unformalized": unformalized,
        "errored": errored,
    }


def main() -> int:
    args = [a.upper() for a in sys.argv[1:]] or list(DATASETS.keys())
    results = []
    for label in args:
        if label not in DATASETS:
            print(f"unknown set: {label}", file=sys.stderr)
            return 2
        formalizations_rel, totals_rel = DATASETS[label]
        results.append(_run(label, formalizations_rel, totals_rel))

    print()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for r in results:
        print(f"{r['label']}: {len(r['passed'])}/{r['total']} PROVED  "
              f"(stuck={len(r['stuck'])}, unformalized={len(r['unformalized'])}, "
              f"errored={len(r['errored'])})")
        if r["unformalized"]:
            print(f"  unformalized: {r['unformalized']}")
        if r["stuck"]:
            print(f"  stuck: {[pid for pid, _ in r['stuck']]}")
        if r["errored"]:
            print(f"  errored: {[pid for pid, _ in r['errored']]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
