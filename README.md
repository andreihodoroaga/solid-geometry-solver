# Solid Geometry Solver

A neuro-symbolic solver for 8th-grade-curriculum solid geometry, built for the
master's thesis *Automated Solving of Geometry Problems through Deep Learning
Methods*. It has two parts:

- **A deterministic engine** (`solver/`) — a forward-chaining saturation prover
  over a vocabulary of solid-geometry shapes, curriculum theorems, and goal
  types. It reasons synthetically (no coordinates or vectors) and emits a
  human-readable proof in which every step names the theorem it applies.
- **An auxiliary-construction model** (`solver/aux_model/`) — a LoRA fine-tune
  of `Qwen2.5-Math-1.5B-Instruct` that proposes the auxiliary constructions
  (midpoints, feet of perpendiculars, intersections, …) the engine cannot
  invent on its own. See [`solver/aux_model/README.md`](solver/aux_model/README.md).

## Layout

```
solver/            deterministic engine
  __main__.py      CLI entry point
  adapter.py       load a formalization, populate facts, run the engine
  engine.py        saturation, goal checking, proof back-tracing
  factbase.py      the fact base / derivation graph
  theorems.py      the theorem bank (rules)
  shapes/          parameterized shape library (cube, prism, pyramid, …)
  benchmark.py     end-to-end coverage on the OLM/OJM/ONM benchmarks
  aux_model/       LoRA fine-tuning + inference for auxiliary constructions
dataset/           machine-readable problem formalizations and statements
```

## Requirements

- Python 3.10+ (developed on 3.14)
- `sympy` (for the engine's symbolic arithmetic)

```bash
pip install -r requirements.txt
```

The auxiliary-construction model additionally needs
[`mlx-lm`](https://github.com/ml-explore/mlx-lm) (Apple Silicon); its setup is
described in [`solver/aux_model/README.md`](solver/aux_model/README.md).

## Running the engine

Run all commands from the repository root (the engine resolves `dataset/`
relative to the working directory).

Prove a single problem:

```bash
python -m solver <problem_id>
```

`problem_id` 1–999 is looked up in `dataset/formalizations_OLM.json`; ids 1000+
in `dataset/formalizations_unit.json`. You can also pass an explicit
formalizations file as a second argument:

```bash
python -m solver 3 dataset/formalizations_OJM.json
```

Useful flags:

- `--json` — also dump the pruned proof trace as JSON
- `--full` — print the full (unpruned) saturation trace

Run a whole set:

```bash
python -m solver --all       # every problem in formalizations_OLM.json
python -m solver --unit      # the unit-test set (formalizations_unit.json)
```

## Benchmarks

Engine-only coverage against the full OLM, OJM, and ONM problem sets (problems
without a formalization, or that error out, count as failures):

```bash
python -m solver.benchmark          # all three sets
python -m solver.benchmark OLM      # a single set
```

## Auxiliary-construction model

Training, inference, and the loop that turns model proposals into engine
constructions are documented in
[`solver/aux_model/README.md`](solver/aux_model/README.md).
