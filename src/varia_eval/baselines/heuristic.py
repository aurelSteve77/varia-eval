"""Deterministic price / volume / mix decomposition: a strong, often forgotten baseline."""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl
from varia_common.answer import AgentAnswer, CauseClaim
from varia_common.taxonomy import Verdict


@dataclass(frozen=True)
class SegmentEffects:
    segment: dict[str, str]
    price_effect: float
    volume_effect: float


def price_volume_effects(
    budget: pl.DataFrame, actual: pl.DataFrame, keys: list[str]
) -> list[SegmentEffects]:
    """Classic split per segment: price effect = (P_a - P_b) x Q_a, volume = (Q_a - Q_b) x P_b.

    Both frames hold ``keys``, ``quantity`` and ``amount``.
    """
    agg = [pl.col("quantity").sum(), pl.col("amount").sum()]
    b = budget.group_by(keys).agg(agg)
    a = actual.group_by(keys).agg(agg)
    joined = b.join(a, on=keys, suffix="_a", how="full", coalesce=True).with_columns(
        pl.col("quantity", "amount", "quantity_a", "amount_a").fill_null(0.0)
    )
    joined = joined.with_columns(
        (pl.col("amount") / pl.col("quantity")).alias("p_b"),
        (pl.col("amount_a") / pl.col("quantity_a")).alias("p_a"),
    )
    joined = joined.with_columns(pl.col("p_b", "p_a").fill_nan(0.0))
    effects = []
    for row in joined.iter_rows(named=True):
        effects.append(
            SegmentEffects(
                segment={k: str(row[k]) for k in keys},
                price_effect=(row["p_a"] - row["p_b"]) * row["quantity_a"],
                volume_effect=(row["quantity_a"] - row["quantity"]) * row["p_b"],
            )
        )
    return effects


def heuristic_answer(effects: list[SegmentEffects], noise_threshold: float) -> AgentAnswer:
    """Name the largest single effect, or ``none`` if nothing exceeds the noise threshold.

    The impact is the segment's whole variance (price + volume effect = actual - budget): a
    volume change also moves the segment's average price (the orders lost are not average ones),
    so the volume effect alone misses part of the revenue impact.
    """
    candidates = [(abs(e.price_effect), "price", e) for e in effects] + [
        (abs(e.volume_effect), "volume", e) for e in effects
    ]
    size, node, top = max(candidates, key=lambda c: c[0])
    if size < noise_threshold:
        return AgentAnswer(verdict=Verdict.NONE, explanation="No effect above noise.")
    return AgentAnswer(
        verdict=Verdict.BUSINESS,
        cause=CauseClaim(node=node, segment=top.segment),
        impact_eur=top.price_effect + top.volume_effect,
        explanation=f"Largest {node} effect in {top.segment}.",
    )
