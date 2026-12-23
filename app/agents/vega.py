"""Optional Vega provider for long-context and multimodal decisions.

Vega ships inside the ``laya`` package: ``laya.Agent(vegaml=True)`` swaps Laya's small text
encoder for a 0.8B decoder reader (or ``vegaml="4b"``) that reads about 73k tokens, images,
audio and video, and adds a conformal prediction set, an ``abstain`` flag and a per-answer
``route`` of ``auto`` or ``review``. Vega's own guidance is to gate on ``route`` rather than on
the top-1 confidence, so this provider abstains whenever Vega says ``review``, abstains, or
leaves more than one option in its prediction set.

The provider is off by default and loads the agent only on first use. Tests inject a fake
agent, so nothing here downloads weights.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from app.agents.decisions import (
    AbstentionPolicy,
    DecisionAnswer,
    DecisionProvider,
    DecisionProviderError,
    DecisionQuestion,
    to_answer,
)
from app.agents.jev import answer_probabilities, answers_by_id, to_jev_questions

MEDIA_KINDS = ("image", "audio", "video")


class VegaAgent(Protocol):
    def predict(self, state: Any = None, questions: Any = None, **media: Any) -> Mapping[str, Any]: ...

    def predict_long(self, state: Any, questions: Any) -> Mapping[str, Any]: ...


def _load_agent(model: str) -> VegaAgent:
    try:
        import laya
    except ImportError as exc:
        raise RuntimeError("Install the vega extra to use VegaDecisionProvider") from exc
    return laya.Agent(vegaml=True if model == "default" else model)


class VegaDecisionProvider:
    """Answer typed questions with Vega over long text, images, audio and video."""

    name = "vega"

    def __init__(
        self,
        agent: VegaAgent | None = None,
        *,
        model: str = "default",
        long_context_chars: int = 20_000,
        policy: AbstentionPolicy | None = None,
    ) -> None:
        if long_context_chars < 1:
            raise ValueError("long_context_chars must be positive")
        self.model = model
        self.long_context_chars = long_context_chars
        # Vega routes on its conformal set, so the confidence floor defaults to off.
        self.policy = policy or AbstentionPolicy(min_confidence=0.0, min_margin=0.0)
        self._agent = agent

    @property
    def agent(self) -> VegaAgent:
        if self._agent is None:
            self._agent = _load_agent(self.model)
        return self._agent

    def decide(self, state: str, questions: Sequence[DecisionQuestion]) -> list[DecisionAnswer]:
        if not state.strip():
            raise ValueError("state must be non-empty")
        _check_questions(questions)
        payload = to_jev_questions(questions)
        call = self.agent.predict_long if len(state) > self.long_context_chars else self.agent.predict
        return self._answers(questions, _call(call, state, payload))

    def decide_media(
        self, questions: Sequence[DecisionQuestion], *, kind: str, content: Any
    ) -> list[DecisionAnswer]:
        """Decide about an image, an audio clip or a video through Vega's own encoders."""
        if kind not in MEDIA_KINDS:
            raise ValueError(f"kind must be one of {MEDIA_KINDS}")
        if content is None:
            raise ValueError("content must not be None")
        _check_questions(questions)
        payload = to_jev_questions(questions)
        return self._answers(questions, _call(self.agent.predict, questions=payload, **{kind: content}))

    def _answers(
        self, questions: Sequence[DecisionQuestion], body: Mapping[str, Any]
    ) -> list[DecisionAnswer]:
        answers = answers_by_id(body)
        missing = [q.id for q in questions if q.id not in answers]
        if missing:
            raise DecisionProviderError(f"Vega did not answer: {missing}")
        return [self._answer(q, answers[q.id]) for q in questions]

    def _answer(self, question: DecisionQuestion, raw: Mapping[str, Any]) -> DecisionAnswer:
        answer = to_answer(question, answer_probabilities(question, raw), self.policy)
        prediction_set = raw.get("prediction_set")
        why = None
        if raw.get("abstain"):
            why = "Vega abstained"
        elif raw.get("route") == "review":
            why = "Vega routed the answer to review"
        elif isinstance(prediction_set, (list, tuple)) and len(prediction_set) > 1:
            why = f"Vega's prediction set holds {len(prediction_set)} options"
        if why is None:
            return answer
        return DecisionAnswer(
            question.id, None, answer.confidence, answer.probabilities, True, why
        )


class SwitchingDecisionProvider:
    """Laya for short text, Vega for long text and for anything Laya will not decide."""

    def __init__(
        self, fast: DecisionProvider, thorough: DecisionProvider, *, max_fast_chars: int = 2_000
    ) -> None:
        if max_fast_chars < 1:
            raise ValueError("max_fast_chars must be positive")
        self.fast = fast
        self.thorough = thorough
        self.max_fast_chars = max_fast_chars
        self.name = f"{fast.name}+{thorough.name}"

    def decide(self, state: str, questions: Sequence[DecisionQuestion]) -> list[DecisionAnswer]:
        if len(state) > self.max_fast_chars:
            return self.thorough.decide(state, questions)
        try:
            first = self.fast.decide(state, questions)
        except DecisionProviderError:
            return self.thorough.decide(state, questions)
        unsure = [q for q, a in zip(questions, first, strict=True) if a.abstained]
        if not unsure:
            return first
        second = {a.question_id: a for a in self.thorough.decide(state, unsure)}
        return [second.get(a.question_id, a) for a in first]


def _check_questions(questions: Sequence[DecisionQuestion]) -> None:
    if not questions or len({q.id for q in questions}) != len(questions):
        raise ValueError("questions must be non-empty with unique ids")


def _call(fn: Any, *args: Any, **kwargs: Any) -> Mapping[str, Any]:
    try:
        return fn(*args, **kwargs)
    except (RuntimeError, ValueError, OSError) as exc:
        raise DecisionProviderError(f"Vega failed: {exc}") from exc
