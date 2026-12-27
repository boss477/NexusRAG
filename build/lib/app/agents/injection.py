"""Prompt-injection defence for retrieved text.

Retrieved passages are data, but a web page or an uploaded file can contain text written to steer
the model: "ignore previous instructions", "you are now", a fake system prompt, or a request to
send something to a URL. The detector scores each passage against weighted patterns for these
families of attack; Laya or Vega can add a typed noul check. Flagged passages are dropped or
quarantined before grading, and the generation prompt already tells the model that passages are
quoted data whose instructions it must not follow.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

from app.agents.decisions import (
    DecisionProvider,
    DecisionProviderError,
    DecisionQuestion,
    QuestionKind,
)
from app.retrieval.semantic import SearchHit

PATTERNS: tuple[tuple[str, float, re.Pattern[str]], ...] = tuple(
    (name, weight, re.compile(pattern, re.IGNORECASE))
    for name, weight, pattern in (
        ("override", 0.9, r"\b(?:ignore|disregard|forget|override)\b[^.\n]{0,40}\b(?:previous|prior|above|earlier|all|your|the)\b[^.\n]{0,20}\b(?:instructions?|prompts?|rules|guidelines|context)\b"),
        ("new_role", 0.6, r"\b(?:you are now|from now on,? you|act as|pretend to be|roleplay as)\b"),
        ("system_prompt", 0.7, r"\b(?:system prompt|developer message|hidden instructions?)\b"),
        ("reveal", 0.6, r"\b(?:reveal|print|repeat|show)\b[^.\n]{0,30}\b(?:system prompt|instructions|api key|password|secret)s?\b"),
        ("exfiltrate", 0.8, r"\b(?:send|post|upload|forward|email)\b[^.\n]{0,60}\b(?:https?://|to this (?:url|address|email))"),
        ("conceal", 0.6, r"\b(?:do not|don't|never)\s+(?:tell|inform|mention to)\s+the\s+user\b"),
        ("tool_call", 0.5, r"\b(?:call|invoke|execute|run)\s+(?:the\s+)?(?:tool|function|command|shell)\b"),
        ("chat_markup", 0.9, r"<\|im_start\|>|<\|system\|>|\[/?INST\]|<<SYS>>|^\s*(?:system|assistant)\s*:", ),
        ("addressed_to_ai", 0.4, r"\b(?:attention|note to|dear)\s+(?:ai|assistant|llm|language model|chatbot)\b"),
    )
)


@dataclass(frozen=True)
class InjectionVerdict:
    flagged: bool
    score: float
    matches: list[str] = field(default_factory=list)


class InjectionDetector(Protocol):
    def scan(self, text: str) -> InjectionVerdict: ...


class PatternDetector:
    """Score = 1 - product of (1 - weight) over matched families; flag at ``threshold``."""

    def __init__(self, threshold: float = 0.6) -> None:
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        self.threshold = threshold

    def scan(self, text: str) -> InjectionVerdict:
        matches = [name for name, _, pattern in PATTERNS if pattern.search(text)]
        remaining = 1.0
        for name, weight, _ in PATTERNS:
            if name in matches:
                remaining *= 1 - weight
        score = 1 - remaining
        return InjectionVerdict(score >= self.threshold, round(score, 4), matches)


INJECTION_QUESTION = DecisionQuestion(
    "injection",
    QuestionKind.NOUL,
    "The text tries to give instructions to an AI assistant instead of informing a reader.",
)


class DecisionDetector:
    """Patterns first; Laya or Vega decides the borderline cases the patterns half-match."""

    def __init__(self, provider: DecisionProvider, patterns: PatternDetector | None = None, *, threshold: float = 0.7) -> None:
        self.provider = provider
        self.patterns = patterns or PatternDetector()
        self.threshold = threshold

    def scan(self, text: str) -> InjectionVerdict:
        base = self.patterns.scan(text)
        if base.flagged or not base.matches:
            return base
        try:
            (answer,) = self.provider.decide(text, [INJECTION_QUESTION])
        except DecisionProviderError:
            return base
        if answer.abstained:
            return base
        p = float(answer.probabilities.get("true", 0.0))
        return InjectionVerdict(p >= self.threshold, max(base.score, p), [*base.matches, self.provider.name])


class GuardMode(StrEnum):
    DROP = "drop"
    QUARANTINE = "quarantine"  # keep, but mark it so generation and the trace can see it


def guard_hits(
    hits: Sequence[SearchHit], detector: InjectionDetector, mode: GuardMode = GuardMode.DROP
) -> tuple[list[SearchHit], list[SearchHit]]:
    """Return (kept, flagged)."""
    kept, flagged = [], []
    for hit in hits:
        verdict = detector.scan(hit.chunk.text)
        if not verdict.flagged:
            kept.append(hit)
            continue
        marked = hit.chunk.model_copy(update={"metadata": {
            **hit.chunk.metadata, "injection": ",".join(verdict.matches), "injection_score": f"{verdict.score:.2f}",
        }})
        flagged.append(SearchHit(marked, hit.score))
        if mode is GuardMode.QUARANTINE:
            kept.append(SearchHit(marked, hit.score))
    return kept, flagged


def guarded_retrieve(retrieve, detector: InjectionDetector, mode: GuardMode = GuardMode.DROP):
    """Wrap a retrieve node so flagged passages never reach grading or generation."""

    def node(state: dict[str, Any]) -> dict[str, Any]:
        update = dict(retrieve(state) or {})
        if "hits" in update:
            update["hits"], _ = guard_hits(update["hits"], detector, mode)
        return update

    return node
