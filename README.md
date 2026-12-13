# varia-eval

Benchmark runner, baselines and metrics for varia-bench.

Part of **Varia**, a project that trains small open models to explain why a KPI deviates from its
budget, with reinforcement learning inside a real agent harness. Full specification:
[varia-common/docs/SPEC.md](https://github.com/aurelSteve77/varia-common/blob/main/docs/SPEC.md).

## What it does

Splits: in-distribution, unseen causes, real schemas, large schemas, controls, and
**varia-real** (real, documented causes). One attempt per task, fixed temperature, same tool
budget for every agent.

Metrics: cause accuracy, impact error, grounded-investigation rate, lucky-guess rate, false-alarm
rate on controls, tool calls, tokens and cost per task.

Baselines: a deterministic price/volume/mix heuristic (strong and often forgotten), the base model
in the same harness, and a frontier model in the same harness.

## Layout

```text
src/varia_eval/
├── baselines/heuristic.py   # price / volume decomposition baseline
├── metrics.py               # summary metrics from scored episodes
├── runner.py                # run the heuristic or a model over a split, resumable
└── cli.py                   # varia-eval run
```

## Install

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/). Shared models come from
[varia-common](https://github.com/aurelSteve77/varia-common) through a git source.

```bash
uv sync --all-groups
uv run pytest
```

Working on `varia-common` at the same time? Keep both clones side by side and run
`uv run --with-editable ../varia-common pytest`.

## Usage

```bash
uv run varia-eval run ../varia-env/bench/olist/dev.jsonl --agent heuristic --out runs/heuristic
# a model served at an OpenAI-compatible URL (vLLM, or varia-harness serve-local)
uv sync --extra agent
uv run varia-eval run ../varia-env/bench/olist/dev.jsonl --agent Qwen/Qwen3.5-2B \
    --base-url http://127.0.0.1:8000/v1 --out runs/qwen35-2b
```

## Status

Phase 0: heuristic baseline and model runs through varia-harness, episodes written as they finish (an interrupted run resumes). Results: [docs/phase0.md](docs/phase0.md).

## Development

```bash
uv run ruff format . && uv run ruff check .
uv run mypy src
uv run pytest
```

## License

MIT
