import io
import json
import urllib.error

import pytest

from app.agents import (
    AbstentionPolicy,
    DecisionProviderError,
    DecisionQuestion,
    DecisionRouter,
    HttpLayaTransport,
    LayaDecisionProvider,
    QuestionKind,
    Route,
    RuleBasedRouter,
    build_router,
)
from app.agents.decisions import calibrate
from app.config import Settings


class FakeTransport:
    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def predict(self, state, questions):
        self.calls.append((state, [q.id for q in questions]))
        if isinstance(self.answers, Exception):
            raise self.answers
        return self.answers


ROUTE_PROBS = {"document": 0.05, "sql": 0.85, "web": 0.04, "multimodal": 0.03, "memory": 0.03}


def test_question_validation() -> None:
    with pytest.raises(ValueError):
        DecisionQuestion("q", QuestionKind.CHOICE, "pick", ("only",))
    with pytest.raises(ValueError):
        DecisionQuestion("q", QuestionKind.NOUL, "true?", ("a", "b"))
    assert DecisionQuestion("q", QuestionKind.NOUL, "true?").labels == ("true", "false")


def test_provider_returns_typed_answers_for_every_question_type() -> None:
    questions = [
        DecisionQuestion("route", QuestionKind.CHOICE, "route?", tuple(r.value for r in Route)),
        DecisionQuestion("sufficient", QuestionKind.NOUL, "Is the evidence sufficient?"),
        DecisionQuestion("urgency", QuestionKind.SCORE, "How urgent?", ("low", "medium", "high")),
    ]
    transport = FakeTransport(
        {"route": ROUTE_PROBS, "sufficient": {"p": 0.9}, "urgency": {"low": 0.1, "medium": 0.2, "high": 0.7}}
    )
    answers = LayaDecisionProvider(transport).decide("total sales per month", questions)
    assert [(a.question_id, a.label) for a in answers] == [
        ("route", "sql"), ("sufficient", "true"), ("urgency", "high"),
    ]
    assert answers[1].probabilities == pytest.approx({"true": 0.9, "false": 0.1})
    assert transport.calls == [("total sales per month", ["route", "sufficient", "urgency"])]


def test_low_confidence_and_narrow_margin_abstain() -> None:
    q = DecisionQuestion("route", QuestionKind.CHOICE, "route?", ("document", "sql"))
    low = LayaDecisionProvider(FakeTransport({"route": {"document": 0.55, "sql": 0.45}}))
    (answer,) = low.decide("x", [q])
    assert answer.abstained and answer.label is None and "below 0.60" in answer.reason

    narrow = LayaDecisionProvider(
        FakeTransport({"route": {"document": 0.62, "sql": 0.38}}),
        AbstentionPolicy(min_confidence=0.6, min_margin=0.3),
    )
    (answer,) = narrow.decide("x", [q])
    assert answer.abstained and "margin" in answer.reason


def test_temperature_softens_overconfident_answers() -> None:
    soft = calibrate({"a": 0.9, "b": 0.1}, temperature=2.0)
    assert soft["a"] < 0.9 and sum(soft.values()) == pytest.approx(1.0)
    q = DecisionQuestion("route", QuestionKind.CHOICE, "route?", ("document", "sql"))
    provider = LayaDecisionProvider(
        FakeTransport({"route": {"document": 0.7, "sql": 0.3}}), AbstentionPolicy(temperature=3.0)
    )
    assert provider.decide("x", [q])[0].abstained


def test_provider_rejects_unoffered_options_and_missing_answers() -> None:
    q = DecisionQuestion("route", QuestionKind.CHOICE, "route?", ("document", "sql"))
    with pytest.raises(DecisionProviderError):
        LayaDecisionProvider(FakeTransport({"route": {"made_up": 1.0}})).decide("x", [q])
    with pytest.raises(DecisionProviderError):
        LayaDecisionProvider(FakeTransport({})).decide("x", [q])


def test_router_uses_laya_when_confident() -> None:
    router = DecisionRouter(LayaDecisionProvider(FakeTransport({"route": ROUTE_PROBS})))
    decision = router.route("Explain reciprocal rank fusion")
    assert decision.route is Route.SQL and decision.source == "laya"
    assert decision.confidence == pytest.approx(0.85)


def test_router_falls_back_to_rules_on_abstain_and_failure() -> None:
    unsure = {"document": 0.3, "sql": 0.3, "web": 0.2, "multimodal": 0.1, "memory": 0.1}
    decision = DecisionRouter(LayaDecisionProvider(FakeTransport({"route": unsure}))).route(
        "latest news today"
    )
    assert decision.route is Route.WEB and decision.source == "rules"
    assert decision.reason.startswith("laya abstained")

    broken = DecisionRouter(
        LayaDecisionProvider(FakeTransport(DecisionProviderError("connection refused")))
    )
    decision = broken.route("average order total")
    assert decision.route is Route.SQL and decision.reason.startswith("laya failed")


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_http_transport_speaks_jev_protocol_with_bearer_token() -> None:
    seen = {}

    def opener(request, timeout):
        seen["url"], seen["timeout"] = request.full_url, timeout
        seen["auth"] = request.get_header("Authorization")
        seen["body"] = json.loads(request.data)
        return FakeResponse(
            json.dumps(
                {
                    "model": "laya",
                    "answers": {
                        "route": {"type": "choice", "choice": "sql", "confidence": 0.85,
                                  "probabilities": ROUTE_PROBS},
                        "ok": {"type": "noul", "noul": 0.8},
                    },
                    "usage": {"input_tokens": 12, "output_tokens": 0},
                }
            ).encode()
        )

    transport = HttpLayaTransport(
        "http://laya:8080/", api_key="secret", timeout_seconds=1.5, opener=opener
    )
    route = DecisionQuestion("route", QuestionKind.CHOICE, "route?", tuple(ROUTE_PROBS))
    ok = DecisionQuestion("ok", QuestionKind.NOUL, "is it fine?")
    assert transport.predict("query", [route, ok]) == {"route": ROUTE_PROBS, "ok": {"p": 0.8}}
    assert seen["url"] == "http://laya:8080/v1/systemone" and seen["timeout"] == 1.5
    assert seen["auth"] == "Bearer secret"
    assert seen["body"] == {
        "state": "query",
        "questions": {
            "route": {"type": "choice", "instructions": "route?", "criteria": list(ROUTE_PROBS)},
            "ok": {"type": "noul", "instructions": "is it fine?"},
        },
    }


def test_http_transport_wraps_network_and_format_errors() -> None:
    def refuse(request, timeout):
        raise urllib.error.URLError("refused")

    q = DecisionQuestion("route", QuestionKind.CHOICE, "route?", ("document", "sql"))
    with pytest.raises(DecisionProviderError):
        HttpLayaTransport("http://laya:8080", opener=refuse).predict("q", [q])
    with pytest.raises(DecisionProviderError):
        HttpLayaTransport(
            "http://laya:8080", opener=lambda r, timeout: FakeResponse(b'{"nope": 1}')
        ).predict("q", [q])
    with pytest.raises(ValueError):
        HttpLayaTransport("laya:8080")


def test_build_router_defaults_to_rules_and_needs_url_for_laya() -> None:
    assert isinstance(build_router(Settings(_env_file=None)), RuleBasedRouter)
    with pytest.raises(ValueError):
        build_router(Settings(_env_file=None, decision_provider="laya"))
    router = build_router(
        Settings(_env_file=None, decision_provider="laya", laya_base_url="http://localhost:8080")
    )
    assert isinstance(router, DecisionRouter)
