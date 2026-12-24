"""Reflection: check a generated answer against its own citations before it is returned.

Each answer sentence is checked against the passages it cites. Groundedness is the share of
sentences that at least one cited passage supports. A cited passage that contradicts a sentence
is recorded and lowers confidence. The verdict is to accept the answer, retry retrieval with a
rewritten query while the retry budget lasts, or abstain.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

from app.agents.correction import split_sentences
from app.agents.decisions import (
    DecisionProvider,
    DecisionProviderError,
    DecisionQuestion,
    QuestionKind,
)
from app.agents.grading import LexicalGrader
from app.retrieval.semantic import SearchHit

_MARKER = re.compile(r"\[(\d+)\]")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_NEGATION = re.compile(r"\b(?:not|no|never|none|cannot|can't|isn't|aren't|wasn't|doesn't|don't)\b", re.IGNORECASE)


class Verdict(StrEnum):
    ACCEPT = "accept"
    RETRY = "retry"
    ABSTAIN = "abstain"


class SupportChecker(Protocol):
    name: str

    def support(self, claim: str, passage: str) -> float | None: ...

    def contradiction(self, claim: str, passage: str) -> float | None: ...


class LexicalSupport:
    """Dependency-free baseline.

    Support is the share of the claim's content words found in the passage. A contradiction is
    flagged when the claim and passage overlap strongly but disagree on a number, or when one
    is negated and the other is not.
    """

    name = "lexical"

    def __init__(self) -> None:
        self._overlap = LexicalGrader()

    def support(self, claim: str, passage: str) -> float | None:
        return self._overlap.score(_MARKER.sub("", claim), passage)

    def contradiction(self, claim: str, passage: str) -> float | None:
        claim = _MARKER.sub("", claim)
        overlap = self._overlap.score(claim, passage) or 0.0
        if overlap < 0.5:
            return 0.0
        claim_numbers, passage_numbers = set(_NUMBER.findall(claim)), set(_NUMBER.findall(passage))
        if claim_numbers and passage_numbers and not claim_numbers & passage_numbers:
            return 1.0
        if bool(_NEGATION.search(claim)) != bool(_NEGATION.search(passage)):
            return 0.6
        return 0.0


SUPPORTS = DecisionQuestion("supports", QuestionKind.NOUL, "The passage supports the claim.")
CONTRADICTS = DecisionQuestion("contradicts", QuestionKind.NOUL, "The passage contradicts the claim.")


class DecisionSupport:
    """Ask Laya or Vega both questions at once; an abstention gives no score."""

    def __init__(self, provider: DecisionProvider) -> None:
        self.provider = provider
        self.name = provider.name
        self._cache: dict[tuple[str, str], tuple[float | None, float | None]] = {}

    def _ask(self, claim: str, passage: str) -> tuple[float | None, float | None]:
        key = (claim, passage)
        if key not in self._cache:
            state = f"Claim: {_MARKER.sub('', claim).strip()}\nPassage: {passage}"
            try:
                answers = self.provider.decide(state, [SUPPORTS, CONTRADICTS])
            except DecisionProviderError:
                answers = []
            scores = [None if a.abstained else a.probabilities.get("true") for a in answers]
            self._cache[key] = (scores[0], scores[1]) if len(scores) == 2 else (None, None)
        return self._cache[key]

    def support(self, claim: str, passage: str) -> float | None:
        return self._ask(claim, passage)[0]

    def contradiction(self, claim: str, passage: str) -> float | None:
        return self._ask(claim, passage)[1]


@dataclass(frozen=True)
class Reflection:
    verdict: Verdict
    groundedness: float
    confidence: float
    unsupported: list[str] = field(default_factory=list)
    contradictions: list[str] = field(default_factory=list)
    reason: str = ""


class Reflector:
    def __init__(
        self,
        checker: SupportChecker | None = None,
        *,
        support_threshold: float = 0.5,
        contradiction_threshold: float = 0.5,
        min_confidence: float = 0.75,
    ) -> None:
        for value in (support_threshold, contradiction_threshold, min_confidence):
            if not 0.0 <= value <= 1.0:
                raise ValueError("thresholds must be between 0 and 1")
        self.checker = checker or LexicalSupport()
        self.support_threshold = support_threshold
        self.contradiction_threshold = contradiction_threshold
        self.min_confidence = min_confidence

    def reflect(self, answer: str | None, evidence: Sequence[SearchHit], *, can_retry: bool) -> Reflection:
        low = Verdict.RETRY if can_retry else Verdict.ABSTAIN
        if not answer:
            return Reflection(low, 0.0, 0.0, reason="no answer to check")
        sentences = split_sentences(answer)
        unsupported, contradictions = [], []
        for sentence in sentences:
            passages = [
                evidence[int(m) - 1].chunk.text
                for m in _MARKER.findall(sentence)
                if 0 < int(m) <= len(evidence)
            ]
            supports = [self.checker.support(sentence, p) for p in passages]
            if not any(s is not None and s >= self.support_threshold for s in supports):
                unsupported.append(sentence)
            if any(
                (c := self.checker.contradiction(sentence, p)) is not None
                and c >= self.contradiction_threshold
                for p in passages
            ):
                contradictions.append(sentence)
        groundedness = 1 - len(unsupported) / len(sentences)
        confidence = groundedness * (1 - len(contradictions) / len(sentences))
        if confidence >= self.min_confidence and not contradictions:
            return Reflection(Verdict.ACCEPT, groundedness, confidence, unsupported, contradictions)
        reason = (
            f"{len(contradictions)} sentence(s) contradict their sources"
            if contradictions
            else f"confidence {confidence:.2f} is below {self.min_confidence:.2f}"
        )
        return Reflection(low, groundedness, confidence, unsupported, contradictions, reason)


def make_reflect_node(reflector: Reflector):
    """Graph node: score the answer; withdraw it when the verdict is not accept."""

    def reflect_node(state: dict[str, Any]) -> dict[str, Any]:
        can_retry = state.get("retries", 0) < state.get("max_retries", 0)
        result = reflector.reflect(state.get("answer"), state.get("relevant", []), can_retry=can_retry)
        update: dict[str, Any] = {"verdict": result.verdict.value, "confidence": result.confidence}
        if result.verdict is not Verdict.ACCEPT:
            update.update(answer=None, citations=[])
        return update

    return reflect_node
