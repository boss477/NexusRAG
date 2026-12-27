"""Sentence-level correction of ambiguous chunks.

An ambiguous chunk often holds one useful sentence among several unrelated ones. The corrector
grades each sentence, keeps the supported ones (plus an ambiguous sentence right next to a
supported one, which often carries the subject a pronoun refers to) and removes the rest.
When sentence grading cannot help, it keeps the whole chunk rather than risk cutting evidence.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.agents.grading import CorrectiveGrader, Grade
from app.retrieval.semantic import SearchHit

_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_BREAK.split(text) if part.strip()]


@dataclass(frozen=True)
class CorrectionResult:
    hit: SearchHit | None  # None when no sentence supports the query
    kept: int
    total: int
    fallback: bool
    reason: str


class SentenceCorrector:
    def __init__(
        self,
        grader: CorrectiveGrader,
        *,
        min_keep_chars: int = 40,
        max_sentences: int = 40,
    ) -> None:
        if min_keep_chars < 0 or max_sentences < 1:
            raise ValueError("min_keep_chars must be >= 0 and max_sentences positive")
        self.grader = grader
        self.min_keep_chars = min_keep_chars
        self.max_sentences = max_sentences

    def correct(self, query: str, hit: SearchHit) -> CorrectionResult:
        sentences = split_sentences(hit.chunk.text)
        total = len(sentences)
        if total <= 1:
            return self._fallback(hit, total, "chunk has a single sentence")
        if total > self.max_sentences:
            return self._fallback(hit, total, f"more than {self.max_sentences} sentences")

        pieces = [
            SearchHit(hit.chunk.model_copy(update={"text": sentence}), hit.score)
            for sentence in sentences
        ]
        graded = self.grader.grade(query, pieces)
        if all(g.score is None for g in graded):
            return self._fallback(hit, total, "no sentence could be graded")
        grades = [g.grade for g in graded]

        relevant = {i for i, grade in enumerate(grades) if grade is Grade.RELEVANT}
        if not relevant:
            return CorrectionResult(None, 0, total, False, "no sentence supports the query")
        keep = sorted(
            i
            for i, grade in enumerate(grades)
            if i in relevant or (grade is Grade.AMBIGUOUS and ({i - 1, i + 1} & relevant))
        )
        text = " ".join(sentences[i] for i in keep)
        if len(text) < self.min_keep_chars:
            return self._fallback(hit, total, f"kept text shorter than {self.min_keep_chars} chars")
        metadata = {**hit.chunk.metadata, "corrected": "sentences", "kept_sentences": f"{len(keep)}/{total}"}
        corrected = hit.chunk.model_copy(update={"text": text, "metadata": metadata})
        return CorrectionResult(
            SearchHit(corrected, hit.score), len(keep), total, False, f"kept {len(keep)} of {total} sentences"
        )

    def _fallback(self, hit: SearchHit, total: int, why: str) -> CorrectionResult:
        metadata = {**hit.chunk.metadata, "corrected": "fallback"}
        kept = SearchHit(hit.chunk.model_copy(update={"metadata": metadata}), hit.score)
        return CorrectionResult(kept, total, total, True, f"kept the full chunk: {why}")

    def correct_many(self, query: str, hits: Sequence[SearchHit]) -> list[CorrectionResult]:
        return [self.correct(query, hit) for hit in hits]
