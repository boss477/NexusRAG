"""Corrective grading: label each retrieved chunk relevant, ambiguous or irrelevant.

Graders score how well a passage helps answer a query, from 0 to 1, or return ``None`` when
they will not say. ``CorrectiveGrader`` tries its graders in order (for example Laya or Vega
first, an LLM next, the lexical baseline last), so a provider that abstains or fails hands the
chunk to the next one instead of guessing.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Protocol

from app.agents.decisions import (
    DecisionProvider,
    DecisionProviderError,
    DecisionQuestion,
    QuestionKind,
)
from app.retrieval.semantic import SearchHit

if TYPE_CHECKING:
    from app.agents.correction import SentenceCorrector


class Grade(StrEnum):
    RELEVANT = "relevant"
    AMBIGUOUS = "ambiguous"
    IRRELEVANT = "irrelevant"


class GraderError(RuntimeError):
    """A grader could not produce a usable score."""


@dataclass(frozen=True)
class GradeThresholds:
    relevant: float = 0.7
    irrelevant: float = 0.3

    def __post_init__(self) -> None:
        if not 0.0 <= self.irrelevant < self.relevant <= 1.0:
            raise ValueError("thresholds need 0 <= irrelevant < relevant <= 1")

    def classify(self, score: float) -> Grade:
        if score >= self.relevant:
            return Grade.RELEVANT
        if score <= self.irrelevant:
            return Grade.IRRELEVANT
        return Grade.AMBIGUOUS


@dataclass(frozen=True)
class GradedHit:
    hit: SearchHit
    grade: Grade
    score: float | None
    source: str
    reason: str = ""


class PassageGrader(Protocol):
    name: str

    def score(self, query: str, passage: str) -> float | None: ...


_STOPWORDS = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for", "from", "how", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "were", "what", "when", "where", "which", "who", "why", "with", "about", "can", "could", "should", "would", "i", "we", "you", "our", "your"]
)


def _terms(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in _STOPWORDS}


class LexicalGrader:
    """Dependency-free baseline: the share of the query's content words found in the passage."""

    name = "lexical"

    def score(self, query: str, passage: str) -> float | None:
        wanted = _terms(query)
        if not wanted:
            return None
        return len(wanted & _terms(passage)) / len(wanted)


GRADE_QUESTION = DecisionQuestion(
    "relevant",
    QuestionKind.NOUL,
    "The passage contains information that helps answer the question.",
)


class DecisionGrader:
    """Grade with a typed decision provider (Laya, Vega or both): ``P(true)`` is the score."""

    def __init__(self, provider: DecisionProvider) -> None:
        self.provider = provider
        self.name = provider.name

    def score(self, query: str, passage: str) -> float | None:
        state = f"Question: {query}\nPassage: {passage}"
        try:
            (answer,) = self.provider.decide(state, [GRADE_QUESTION])
        except DecisionProviderError as exc:
            raise GraderError(str(exc)) from exc
        if answer.abstained:
            return None
        return float(answer.probabilities.get("true", 0.0))


LLM_PROMPT = (
    "Rate from 0 to 1 how much the passage helps answer the question. "
    "Reply with the number only.\n\nQuestion: {query}\n\nPassage: {passage}\n\nScore:"
)


class LLMGrader:
    """Fallback grader around any text completion function, such as a chat model call."""

    name = "llm"

    def __init__(self, complete: Callable[[str], str], prompt: str = LLM_PROMPT) -> None:
        self.complete = complete
        self.prompt = prompt

    def score(self, query: str, passage: str) -> float | None:
        try:
            reply = self.complete(self.prompt.format(query=query, passage=passage))
        except Exception as exc:
            raise GraderError(f"LLM grader failed: {exc}") from exc
        match = re.search(r"\d+(?:\.\d+)?", reply or "")
        if not match:
            raise GraderError(f"LLM grader gave no number: {reply!r}")
        value = float(match.group(0))
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise GraderError(f"LLM grader score out of range: {value}")
        return value


class CorrectiveGrader:
    """Grade hits with a chain of graders and fixed thresholds."""

    def __init__(
        self, graders: Sequence[PassageGrader], thresholds: GradeThresholds | None = None
    ) -> None:
        if not graders:
            raise ValueError("at least one grader is required")
        self.graders = tuple(graders)
        self.thresholds = thresholds or GradeThresholds()

    def grade_one(self, query: str, hit: SearchHit) -> GradedHit:
        notes = []
        for grader in self.graders:
            try:
                score = grader.score(query, hit.chunk.text)
            except GraderError as exc:
                notes.append(f"{grader.name} failed ({exc})")
                continue
            if score is None:
                notes.append(f"{grader.name} abstained")
                continue
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                notes.append(f"{grader.name} gave {score}")
                continue
            reason = "; ".join([*notes, f"{grader.name} scored {score:.2f}"])
            return GradedHit(hit, self.thresholds.classify(score), score, grader.name, reason)
        return GradedHit(hit, Grade.AMBIGUOUS, None, "none", "; ".join(notes) or "no grader")

    def grade(self, query: str, hits: Sequence[SearchHit]) -> list[GradedHit]:
        if not query.strip():
            raise ValueError("query must be non-empty")
        return [self.grade_one(query, hit) for hit in hits]


def make_grade_node(grader: CorrectiveGrader, corrector: SentenceCorrector | None = None):
    """Graph node: keep relevant chunks, drop irrelevant ones, and refine ambiguous ones.

    With a corrector, an ambiguous chunk is cut down to its supported sentences and joins the
    relevant evidence, kept whole when sentence grading cannot help, or dropped when no
    sentence supports the query.
    """

    def grade_node(state: dict[str, Any]) -> dict[str, Any]:
        query = state["active_query"]
        graded = grader.grade(query, state.get("hits", []))
        relevant = [g.hit for g in graded if g.grade is Grade.RELEVANT]
        ambiguous = [g.hit for g in graded if g.grade is Grade.AMBIGUOUS]
        if corrector is not None:
            results = corrector.correct_many(query, ambiguous)
            relevant += [r.hit for r in results if r.hit is not None]
            ambiguous = []
        return {"relevant": relevant, "ambiguous": ambiguous}

    return grade_node
