"""Typed decisions shared by the Laya and Vega adapters.

A decision provider answers typed questions about a piece of state with a probability for
every option. NexusRAG turns those probabilities into a label, a confidence and an explicit
abstention, so a low-confidence model answer never silently drives the graph.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol


class QuestionKind(StrEnum):
    CHOICE = "choice"  # pick one of the given options
    SCORE = "score"  # place the state on an ordered scale of options
    NOUL = "noul"  # probability that a statement is true


NOUL_OPTIONS = ("true", "false")


class DecisionProviderError(RuntimeError):
    """The provider could not be reached or returned an unusable answer."""


@dataclass(frozen=True)
class DecisionQuestion:
    id: str
    kind: QuestionKind
    prompt: str
    options: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.id or not self.prompt.strip():
            raise ValueError("question id and prompt must be non-empty")
        if self.kind is QuestionKind.NOUL:
            if self.options:
                raise ValueError("noul questions take no options")
        elif len(self.options) < 2 or len(set(self.options)) != len(self.options):
            raise ValueError(f"{self.kind} questions need at least two distinct options")

    @property
    def labels(self) -> tuple[str, ...]:
        return NOUL_OPTIONS if self.kind is QuestionKind.NOUL else self.options


@dataclass(frozen=True)
class DecisionAnswer:
    question_id: str
    label: str | None
    confidence: float
    probabilities: dict[str, float] = field(default_factory=dict)
    abstained: bool = False
    reason: str = ""


class DecisionProvider(Protocol):
    name: str

    def decide(self, state: str, questions: Sequence[DecisionQuestion]) -> list[DecisionAnswer]: ...


@dataclass(frozen=True)
class AbstentionPolicy:
    """When to refuse a model answer instead of acting on it."""

    min_confidence: float = 0.6
    min_margin: float = 0.1
    temperature: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_confidence <= 1.0 or not 0.0 <= self.min_margin <= 1.0:
            raise ValueError("min_confidence and min_margin must be between 0 and 1")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")


def calibrate(probabilities: Mapping[str, float], temperature: float) -> dict[str, float]:
    """Soften (T > 1) or sharpen (T < 1) a distribution, then renormalize."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if any(not math.isfinite(p) or p < 0 for p in probabilities.values()):
        raise DecisionProviderError("probabilities must be finite and non-negative")
    scaled = {k: (p ** (1.0 / temperature) if p > 0 else 0.0) for k, p in probabilities.items()}
    total = sum(scaled.values())
    if total <= 0:
        raise DecisionProviderError("probabilities sum to zero")
    return {k: v / total for k, v in scaled.items()}


def to_answer(
    question: DecisionQuestion,
    probabilities: Mapping[str, float],
    policy: AbstentionPolicy,
) -> DecisionAnswer:
    """Validate raw probabilities for one question and apply the abstention policy."""
    if question.kind is QuestionKind.NOUL and set(probabilities) == {"p"}:
        p = float(probabilities["p"])
        probabilities = {"true": p, "false": 1.0 - p}
    unknown = set(probabilities) - set(question.labels)
    if unknown:
        raise DecisionProviderError(
            f"answer to {question.id!r} names options that were not offered: {sorted(unknown)}"
        )
    full = {label: float(probabilities.get(label, 0.0)) for label in question.labels}
    calibrated = calibrate(full, policy.temperature)
    ranked = sorted(calibrated.items(), key=lambda item: (-item[1], question.labels.index(item[0])))
    (top, top_p), runner_up = ranked[0], ranked[1][1] if len(ranked) > 1 else 0.0
    margin = top_p - runner_up
    if top_p < policy.min_confidence:
        reason = f"top option {top!r} at {top_p:.2f} is below {policy.min_confidence:.2f}"
        return DecisionAnswer(question.id, None, top_p, calibrated, True, reason)
    if margin < policy.min_margin:
        reason = f"margin {margin:.2f} between the top two options is below {policy.min_margin:.2f}"
        return DecisionAnswer(question.id, None, top_p, calibrated, True, reason)
    return DecisionAnswer(question.id, top, top_p, calibrated, False, f"{top!r} at {top_p:.2f}")
