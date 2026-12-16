from __future__ import annotations

from datetime import UTC, datetime

import polars as pl
import pytest
from varia_common.answer import AgentAnswer, CauseClaim
from varia_common.episode import Episode, TrajectorySource
from varia_common.scoring import compute_reward
from varia_common.task import Difficulty, GoldAnswer, GoldCause
from varia_common.taxonomy import CauseType, Verdict

from varia_eval.baselines.heuristic import heuristic_answer, price_volume_effects
from varia_eval.metrics import difficulty_label, summarize_by


def test_heuristic_finds_price_drop() -> None:
    budget = pl.DataFrame(
        {"region": ["North", "South"], "quantity": [10.0, 10.0], "amount": [100.0, 100.0]}
    )
    actual = pl.DataFrame(
        {"region": ["North", "South"], "quantity": [10.0, 10.0], "amount": [100.0, 90.0]}
    )
    effects = price_volume_effects(budget, actual, ["region"])
    answer = heuristic_answer(effects, noise_threshold=1.0)
    assert answer.verdict is Verdict.BUSINESS
    assert answer.cause is not None and answer.cause.node == "price"
    assert answer.cause.segment == {"region": "South"}
    assert answer.impact_eur == pytest.approx(-10.0)


def test_heuristic_impact_is_whole_segment_variance() -> None:
    """Fewer, pricier orders: the volume effect leads, the impact is actual - budget."""
    budget = pl.DataFrame({"region": ["North"], "quantity": [10.0], "amount": [100.0]})
    actual = pl.DataFrame({"region": ["North"], "quantity": [8.0], "amount": [90.0]})
    effects = price_volume_effects(budget, actual, ["region"])
    answer = heuristic_answer(effects, noise_threshold=1.0)
    assert answer.cause is not None and answer.cause.node == "volume"
    assert answer.impact_eur == pytest.approx(-10.0)


def test_heuristic_says_none_under_noise() -> None:
    frame = pl.DataFrame({"region": ["North"], "quantity": [10.0], "amount": [100.0]})
    effects = price_volume_effects(frame, frame, ["region"])
    assert heuristic_answer(effects, noise_threshold=1.0).verdict is Verdict.NONE


def _episode(task_id: str, answer: AgentAnswer, gold: GoldAnswer) -> Episode:
    episode = Episode(
        episode_id=task_id,
        task_id=task_id,
        model="m",
        harness="none",
        source=TrajectorySource.ROLLOUT,
        started_at=datetime.now(UTC),
        answer=answer,
    )
    episode.reward = compute_reward(answer, gold, consulted=(), n_tool_calls=1)
    return episode


def test_summary_per_difficulty_level() -> None:
    gold = GoldAnswer(
        task_id="control",
        verdict=Verdict.NONE,
        causes=(GoldCause(cause_type=CauseType.NO_ANOMALY, driver_node=None, impact=0.0),),
        evidence_path=(),
    )
    false_alarm = AgentAnswer(
        verdict=Verdict.BUSINESS, cause=CauseClaim(node="price", segment={"r": "x"}), impact_eur=1.0
    )
    episodes = [
        _episode("easy", AgentAnswer(verdict=Verdict.NONE), gold),
        _episode("hard", false_alarm, gold),
    ]
    easy, hard = Difficulty(), Difficulty(n_distractors=2)
    labels = {"easy": difficulty_label(easy), "hard": difficulty_label(hard)}
    summaries = summarize_by(episodes, {"easy": gold, "hard": gold}, labels)
    assert summaries[difficulty_label(easy)].cause_accuracy == 1.0
    assert summaries[difficulty_label(hard)].cause_accuracy == 0.0
    assert summaries[difficulty_label(hard)].false_alarm_rate == 1.0
