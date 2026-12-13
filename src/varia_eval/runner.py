"""Run an agent over a varia-bench split and write scored episodes."""

from __future__ import annotations

from pathlib import Path


def run_split(bench: Path, agent: str, out: Path, *, limit: int | None = None) -> Path:
    """Skeleton (phase 0 onwards):

    1. Read ``TaskRecord`` rows from ``bench``.
    2. For each task, run the agent (``heuristic``, or a model through varia-harness) with one
       attempt at fixed temperature and the same tool budget.
    3. Score with ``varia_common.compute_reward`` against the private gold answers.
    4. Write episodes to ``out`` (JSONL) and a summary table (``metrics.summarize``).
    """
    raise NotImplementedError
