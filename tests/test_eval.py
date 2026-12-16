from __future__ import annotations

import polars as pl
import pytest
from varia_common.taxonomy import Verdict

from varia_eval.baselines.heuristic import heuristic_answer, price_volume_effects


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
