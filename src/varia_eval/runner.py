"""Run an agent over a varia-bench split, score every episode and summarise."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import duckdb
from varia_common.episode import Episode, TrajectorySource
from varia_common.graphs import ColumnRole, TableKind, TaskGraphs
from varia_common.io import read_jsonl
from varia_common.scoring import compute_reward
from varia_common.task import EvidenceKind, EvidenceRef, GoldAnswer, TaskRecord

from varia_eval.baselines.heuristic import heuristic_answer, price_volume_effects
from varia_eval.metrics import Summary, difficulty_label, summarize, summarize_by

HEURISTIC_NOISE_SHARE = 0.01
"""Effects smaller than this share of the budget are treated as noise (same as varia-env)."""


def task_dir(bench: Path, record: TaskRecord) -> Path:
    return bench.parent / Path(record.warehouse_path).parent


def _dimensions(graphs: TaskGraphs) -> list[tuple[str, str, str]]:
    """(dimension, table, key column) for each dimension table of the schema."""
    dims = []
    for table in graphs.schema_.tables:
        if table.kind is not TableKind.DIMENSION:
            continue
        key = next(c.name for c in table.columns if c.role is ColumnRole.KEY)
        dims.append((key.removesuffix("_id"), table.name, key))
    return dims


def run_heuristic(bench: Path, record: TaskRecord) -> Episode:
    """Price / volume decomposition per segment, then the largest effect above noise."""
    directory = task_dir(bench, record)
    graphs = TaskGraphs.model_validate_json((directory / "graphs.json").read_text("utf-8"))
    dims = _dimensions(graphs)
    joins = " ".join(f'JOIN "{t}" USING ({k})' for _, t, k in dims)
    names = ", ".join(f"{d}_name AS {d}" for d, _, _ in dims)
    keys = [d for d, _, _ in dims]
    with duckdb.connect(str(directory / "warehouse.duckdb"), read_only=True) as con:
        actual = con.sql(
            f"SELECT {names}, SUM(quantity) AS quantity, SUM(net_amount) AS amount "
            f"FROM fct_sales {joins} GROUP BY ALL"
        ).pl()
        budget = con.sql(
            f"SELECT {names}, SUM(budget_quantity) AS quantity, SUM(budget_amount) AS amount "
            f"FROM fct_budget {joins} GROUP BY ALL"
        ).pl()
    effects = price_volume_effects(budget, actual, keys)
    threshold = HEURISTIC_NOISE_SHARE * float(budget["amount"].sum())
    answer = heuristic_answer(effects, noise_threshold=threshold)
    consulted = {
        EvidenceRef(kind=EvidenceKind.COLUMN, ref=ref)
        for ref in (
            "fct_sales.net_amount",
            "fct_sales.quantity",
            "fct_budget.budget_amount",
            "fct_budget.budget_quantity",
        )
    }
    if answer.cause is not None:
        node = f"{answer.cause.node}/{'/'.join(answer.cause.segment[k] for k in keys)}"
        consulted.add(EvidenceRef(kind=EvidenceKind.DRIVER, ref=node))
    else:
        consulted.add(EvidenceRef(kind=EvidenceKind.DRIVER, ref="revenue"))
    episode = Episode(
        episode_id=uuid.uuid4().hex,
        task_id=record.spec.task_id,
        model="heuristic",
        harness="none",
        source=TrajectorySource.ROLLOUT,
        started_at=datetime.now(UTC),
        answer=answer,
    )
    if record.gold is not None:
        episode.reward = compute_reward(answer, record.gold, consulted=consulted, n_tool_calls=2)
    return episode


def run_analyst(bench: Path, record: TaskRecord, tool_budget: int) -> Episode:
    """varia-harness's scripted drill-down analyst: no model, real tool calls."""
    from varia_harness.analyst import run_analyst as analyst
    from varia_harness.config import HarnessConfig

    config = HarnessConfig(tool_budget=tool_budget)
    directory = task_dir(bench, record)
    episode: Episode = analyst(
        directory, record.spec.task_id, record.spec.question, config, gold=record.gold
    )
    return episode


async def run_agent(
    bench: Path,
    record: TaskRecord,
    model: str,
    base_url: str,
    tool_budget: int,
    reasoning_effort: str | None = None,
) -> Episode:
    from varia_harness.config import HarnessConfig
    from varia_harness.episode import run_episode

    config = HarnessConfig(
        model=model, base_url=base_url, tool_budget=tool_budget, reasoning_effort=reasoning_effort
    )
    episode: Episode = await run_episode(
        task_dir(bench, record), record.spec.task_id, record.spec.question, config, gold=record.gold
    )
    return episode


def run_split(
    bench: Path,
    agent: str,
    out: Path,
    *,
    base_url: str = "http://localhost:8000/v1",
    tool_budget: int = 30,
    limit: int | None = None,
    reasoning_effort: str | None = None,
) -> tuple[Summary, dict[str, Summary]]:
    """Evaluate ``agent`` on ``bench``: ``heuristic``, ``analyst`` (scripted drill-down through
    the harness tools) or a model name served at ``base_url``.

    Returns the overall summary and one summary per difficulty level, both also written to
    ``summary.json`` (overall metrics at the top level, levels under ``by_level``).
    """
    records = list(read_jsonl(bench, TaskRecord))[:limit]
    golds: dict[str, GoldAnswer] = {r.spec.task_id: r.gold for r in records if r.gold}
    out.mkdir(parents=True, exist_ok=True)
    path = out / "episodes.jsonl"
    done = {e.task_id: e for e in read_jsonl(path, Episode)} if path.exists() else {}
    episodes: list[Episode] = []
    for i, record in enumerate(records, start=1):
        if record.spec.task_id in done:  # resume an interrupted run
            episodes.append(done[record.spec.task_id])
            continue
        started = time.perf_counter()
        if agent == "heuristic":
            episode = run_heuristic(bench, record)
        elif agent == "analyst":
            episode = run_analyst(bench, record, tool_budget)
        else:
            episode = asyncio.run(
                run_agent(bench, record, agent, base_url, tool_budget, reasoning_effort)
            )
        episodes.append(episode)
        with path.open("a", encoding="utf-8") as f:
            f.write(episode.model_dump_json() + "\n")
        reward = episode.reward.total if episode.reward else float("nan")
        print(
            f"[{i}/{len(records)}] {record.spec.task_id} reward={reward:.2f} "
            f"calls={episode.n_tool_calls} {time.perf_counter() - started:.0f}s",
            flush=True,
        )
    summary = summarize(episodes, golds)
    labels = {r.spec.task_id: difficulty_label(r.meta.difficulty) for r in records}
    by_level = summarize_by(episodes, golds, labels)
    report = asdict(summary) | {"by_level": {k: asdict(v) for k, v in by_level.items()}}
    (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return summary, by_level
