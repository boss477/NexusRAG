"""Optional Laya provider for fast typed text decisions.

Laya (convaiinnovations/laya on Hugging Face) is a small open decision model that answers
typed questions with probabilities instead of generating text. NexusRAG talks to a local
``laya-serve`` process over HTTP. The adapter is off by default and every test injects a fake
transport, so nothing here downloads weights or calls a network service.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

from app.agents.decisions import (
    AbstentionPolicy,
    DecisionAnswer,
    DecisionProvider,
    DecisionProviderError,
    DecisionQuestion,
    QuestionKind,
    to_answer,
)
from app.agents.router import QueryRouter, Route, RouteDecision, RuleBasedRouter


class LayaTransport(Protocol):
    def predict(
        self, state: str, questions: Sequence[DecisionQuestion]
    ) -> Mapping[str, Mapping[str, float]]:
        """Return, for each question id, a probability for each option."""


class HttpLayaTransport:
    """POST typed questions to a ``laya-serve`` endpoint (``/v1/systemone``).

    The request and response field names below are NexusRAG's mapping of that endpoint.
    Check them against the laya-serve version you deploy and override ``build_payload`` or
    ``parse_response`` if they differ.
    """

    path = "/v1/systemone"

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        timeout_seconds: float = 2.0,
        opener: Callable[..., Any] = urllib.request.urlopen,
    ) -> None:
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("base_url must be an http(s) URL")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self.url = base_url.rstrip("/") + self.path
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self._open = opener

    def build_payload(self, state: str, questions: Sequence[DecisionQuestion]) -> dict[str, Any]:
        return {
            "state": state,
            "questions": [
                {"id": q.id, "type": q.kind.value, "question": q.prompt, "options": list(q.options)}
                for q in questions
            ],
        }

    def parse_response(self, body: Mapping[str, Any]) -> dict[str, dict[str, float]]:
        try:
            return {
                str(answer["id"]): {str(k): float(v) for k, v in answer["probabilities"].items()}
                for answer in body["answers"]
            }
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise DecisionProviderError("Laya response is missing answers or probabilities") from exc

    def predict(
        self, state: str, questions: Sequence[DecisionQuestion]
    ) -> dict[str, dict[str, float]]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            self.url,
            data=json.dumps(self.build_payload(state, questions)).encode(),
            headers=headers,
            method="POST",
        )
        try:
            with self._open(request, timeout=self.timeout_seconds) as response:
                body = json.loads(response.read().decode())
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise DecisionProviderError(f"Laya request failed: {exc}") from exc
        return self.parse_response(body)


class LayaDecisionProvider:
    """Answer typed questions with Laya, with calibration and explicit abstention."""

    name = "laya"

    def __init__(self, transport: LayaTransport, policy: AbstentionPolicy | None = None) -> None:
        self.transport = transport
        self.policy = policy or AbstentionPolicy()

    def decide(self, state: str, questions: Sequence[DecisionQuestion]) -> list[DecisionAnswer]:
        if not state.strip():
            raise ValueError("state must be non-empty")
        if not questions or len({q.id for q in questions}) != len(questions):
            raise ValueError("questions must be non-empty with unique ids")
        raw = self.transport.predict(state, questions)
        missing = [q.id for q in questions if q.id not in raw]
        if missing:
            raise DecisionProviderError(f"Laya did not answer: {missing}")
        return [to_answer(q, raw[q.id], self.policy) for q in questions]


ROUTE_QUESTION = DecisionQuestion(
    id="route",
    kind=QuestionKind.CHOICE,
    prompt="Which retrieval path can answer this query?",
    options=tuple(route.value for route in Route),
)


class DecisionRouter:
    """Route with a decision provider, falling back to rules when it abstains or fails."""

    def __init__(self, provider: DecisionProvider, fallback: QueryRouter | None = None) -> None:
        self.provider = provider
        self.fallback = fallback or RuleBasedRouter()

    def route(self, query: str) -> RouteDecision:
        if not query.strip():
            raise ValueError("query must be non-empty")
        try:
            (answer,) = self.provider.decide(query, [ROUTE_QUESTION])
        except DecisionProviderError as exc:
            return self._fall_back(query, f"{self.provider.name} failed ({exc})")
        if answer.abstained or answer.label is None:
            return self._fall_back(query, f"{self.provider.name} abstained ({answer.reason})")
        return RouteDecision(Route(answer.label), answer.confidence, answer.reason, self.provider.name)

    def _fall_back(self, query: str, why: str) -> RouteDecision:
        decision = self.fallback.route(query)
        return RouteDecision(
            decision.route, decision.confidence, f"{why}; {decision.reason}", decision.source
        )
