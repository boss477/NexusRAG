"""Translate NexusRAG decision questions to and from the Jev ``/v1/systemone`` shape.

Laya's server speaks this protocol over HTTP, and Laya's in-process ``Agent`` (including its
Vega engine) takes and returns the same shape. Questions are a mapping of id to definition:

* choice: ``{"type": "choice", "instructions": "...", "criteria": ["a", "b"]}``
* score: ``{"type": "score", "instructions": "...", "criteria": ["low", "mid", "high"]}``
* noul: ``{"type": "noul", "instructions": "..."}``, answered with ``P(true)``

Answers come back keyed by the same ids: a choice carries ``choice`` and ``probabilities``,
a score carries ``score``, ``probabilities`` and a ``legend``, and a noul carries ``noul``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from app.agents.decisions import DecisionProviderError, DecisionQuestion, QuestionKind


def to_jev_questions(questions: Sequence[DecisionQuestion]) -> dict[str, dict[str, Any]]:
    payload: dict[str, dict[str, Any]] = {}
    for q in questions:
        definition: dict[str, Any] = {"type": q.kind.value, "instructions": q.prompt}
        if q.kind is not QuestionKind.NOUL:
            definition["criteria"] = list(q.options)
        payload[q.id] = definition
    return payload


def answer_probabilities(question: DecisionQuestion, answer: Mapping[str, Any]) -> dict[str, float]:
    """Return one probability per option for a single Jev answer."""
    try:
        if question.kind is QuestionKind.NOUL:
            return {"p": float(answer["noul"])}
        probabilities = answer["probabilities"]
        if not isinstance(probabilities, Mapping):
            raise TypeError("probabilities must be an object")
        legend = answer.get("legend") if question.kind is QuestionKind.SCORE else None
        result: dict[str, float] = {}
        for key, value in probabilities.items():
            label = str(key)
            if label not in question.options and isinstance(legend, Mapping) and label in legend:
                label = str(legend[label])
            result[label] = float(value)
        return result
    except (KeyError, TypeError, ValueError) as exc:
        raise DecisionProviderError(f"unusable answer for {question.id!r}: {exc}") from exc


def answers_by_id(body: Mapping[str, Any]) -> Mapping[str, Mapping[str, Any]]:
    answers = body.get("answers") if isinstance(body, Mapping) else None
    if not isinstance(answers, Mapping):
        raise DecisionProviderError("response has no answers object")
    return answers
