"""CLI: python -m solver <problem_id> [--json] [--full] [formalizations_OLM.json]
       python -m solver --unit   run all unit tests (dataset/formalizations_unit.json)
       python -m solver --all    run all olympiad problems (dataset/formalizations_OLM.json)

IDs 1..999 → formalizations_OLM.json (olympiad set)
IDs 1000+  → formalizations_unit.json (unit set)

--json   dump structured pruned trace as JSON after the summary
--full   print the full unpruned saturation trace instead of the pruned one
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .adapter import load_problem, solve


def _olympiad_path() -> Path:
    return Path("dataset/formalizations_OLM.json")


def _unit_path() -> Path:
    return Path("dataset/formalizations_unit.json")


def _path_for_id(problem_id: int) -> Path:
    return _unit_path() if problem_id >= 1000 else _olympiad_path()


def main() -> int:
    args = list(sys.argv[1:])
    json_dump = False
    full_trace = False
    if "--json" in args:
        json_dump = True
        args.remove("--json")
    if "--full" in args:
        full_trace = True
        args.remove("--full")
    if "--no-prune" in args:
        full_trace = True
        args.remove("--no-prune")

    if "--unit" in args:
        return _run_all(_unit_path(), "UNIT", full_trace)

    if "--all" in args:
        return _run_all(_olympiad_path(), "OLYMPIAD", full_trace)

    if not args:
        print("usage: python -m solver <problem_id> [--json] [--full]\n"
              "       python -m solver --unit\n"
              "       python -m solver --all",
              file=sys.stderr)
        return 2

    problem_id = int(args[0])
    formalizations = (Path(args[1]) if len(args) >= 2
                      else _path_for_id(problem_id))
    result = solve(formalizations, problem_id, full=full_trace)
    if json_dump:
        print()
        print("=== JSON ===")
        trace_out = result["trace"] if full_trace else result["pruned_trace"]
        print(json.dumps({
            "problem_id": result["problem_id"],
            "goal": result["goal"],
            "proved": result["proved"],
            "iterations": result["iterations"],
            "trace": trace_out,
        }, indent=2, default=str))
    return 0 if result["proved"] else 1


def _run_all(path: Path, label: str, full_trace: bool) -> int:
    data = json.loads(path.read_text())
    ids = [e["problem_id"] for e in data]
    passed = []
    stuck = []
    failed = []
    for pid in ids:
        result = solve(path, pid, verbose=False, full=full_trace)
        steps = len(result["pruned_trace"])
        if result["proved"]:
            tag = f"  PASS   problem {pid:4d}  ({steps} pruned steps)"
            passed.append(tag)
        else:
            reason = result.get("stuck_reason") or "unknown"
            tag = f"  STUCK  problem {pid:4d}  ({reason})"
            stuck.append(tag)
            failed.append(tag)
        print(tag)
    print()
    print(f"=== {label}: {len(passed)}/{len(ids)} passed, "
          f"{len(stuck)} STUCK ===")
    if stuck:
        print("STUCK problems:")
        for f in stuck:
            print(f)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
