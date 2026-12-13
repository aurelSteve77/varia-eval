"""Agent metrics from the spec: accuracy, grounding, lucky guesses, false alarms, cost."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from varia_common.episode import Episode
from varia_common.task import GoldAnswer
from varia_common.taxonomy import Verdict

GROUNDED_THRESHOLD = 0.67
"""Share of the gold evidence path an answer must cover to count as grounded."""


@dataclass(frozen=True)
class Summary:
    n: int
    cause_accuracy: float
    mean_reward: float
    grounded_rate: float
    lucky_guess_rate: float
    false_alarm_rate: float
    mean_tool_calls: float


def summarize(episodes: Sequence[Episode], golds: dict[str, GoldAnswer]) -> Summary:
    scored = [e for e in episodes if e.reward is not None]
    if not scored:
        raise ValueError("no scored episode")
    correct = [e for e in scored if e.reward and e.reward.cause == 1.0]
    grounded = [e for e in correct if e.reward and e.reward.evidence >= GROUNDED_THRESHOLD]
    controls = [e for e in scored if golds[e.task_id].verdict is Verdict.NONE]
    false_alarms = [e for e in controls if e.answer is None or e.answer.verdict is not Verdict.NONE]
    n = len(scored)
    return Summary(
        n=n,
        cause_accuracy=len(correct) / n,
        mean_reward=sum(e.reward.total for e in scored if e.reward) / n,
        grounded_rate=len(grounded) / n,
        lucky_guess_rate=(len(correct) - len(grounded)) / n,
        false_alarm_rate=len(false_alarms) / len(controls) if controls else 0.0,
        mean_tool_calls=sum(e.n_tool_calls for e in scored) / n,
    )
