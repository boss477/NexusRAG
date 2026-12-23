import pytest

from app.agents import (
    DecisionProviderError,
    DecisionQuestion,
    DecisionRouter,
    QuestionKind,
    Route,
    SwitchingDecisionProvider,
    VegaDecisionProvider,
    build_decision_provider,
)
from app.agents.decisions import DecisionAnswer
from app.agents.jev import answer_probabilities, to_jev_questions
from app.config import Settings
from app.evaluation.decisions import (
    ROUTING_CASES,
    SUFFICIENCY_CASES,
    compare_providers,
    evaluate,
)

ROUTES = tuple(r.value for r in Route)
ROUTE_Q = DecisionQuestion("route", QuestionKind.CHOICE, "route?", ROUTES)


def _choice(label, p=0.9, **extra):
    rest = (1 - p) / (len(ROUTES) - 1)
    probs = {r: (p if r == label else rest) for r in ROUTES}
    return {"type": "choice", "choice": label, "confidence": p, "probabilities": probs, **extra}


class FakeVegaAgent:
    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def predict(self, state=None, questions=None, **media):
        self.calls.append(("predict", state, sorted(media)))
        return {"answers": {qid: self.answer for qid in questions}}

    def predict_long(self, state, questions):
        self.calls.append(("predict_long", len(state), []))
        return {"answers": {qid: self.answer for qid in questions}}


def test_jev_translation_covers_score_legend() -> None:
    score = DecisionQuestion("u", QuestionKind.SCORE, "urgency?", ("low", "high"))
    assert to_jev_questions([score]) == {
        "u": {"type": "score", "instructions": "urgency?", "criteria": ["low", "high"]}
    }
    answer = {"score": 1, "probabilities": {"0": 0.2, "1": 0.8}, "legend": {"0": "low", "1": "high"}}
    assert answer_probabilities(score, answer) == {"low": 0.2, "high": 0.8}
    with pytest.raises(DecisionProviderError):
        answer_probabilities(score, {"score": 1})


def test_vega_answers_and_switches_to_long_context() -> None:
    agent = FakeVegaAgent(_choice("document", route="auto", prediction_set=["document"]))
    provider = VegaDecisionProvider(agent, long_context_chars=50)
    (short,) = provider.decide("short query", [ROUTE_Q])
    (long,) = provider.decide("x" * 51, [ROUTE_Q])
    assert short.label == long.label == "document"
    assert [call[0] for call in agent.calls] == ["predict", "predict_long"]


@pytest.mark.parametrize(
    ("extra", "reason"),
    [
        ({"route": "review"}, "routed the answer to review"),
        ({"abstain": True}, "abstained"),
        ({"prediction_set": ["sql", "document"]}, "prediction set holds 2"),
    ],
)
def test_vega_gates_on_route_not_confidence(extra, reason) -> None:
    provider = VegaDecisionProvider(FakeVegaAgent(_choice("sql", p=0.99, **extra)))
    (answer,) = provider.decide("total per month", [ROUTE_Q])
    assert answer.abstained and answer.label is None and reason in answer.reason


def test_vega_decides_about_media() -> None:
    agent = FakeVegaAgent(_choice("multimodal", route="auto"))
    provider = VegaDecisionProvider(agent)
    (answer,) = provider.decide_media([ROUTE_Q], kind="image", content=b"png-bytes")
    assert answer.label == "multimodal"
    assert agent.calls == [("predict", None, ["image"])]
    with pytest.raises(ValueError):
        provider.decide_media([ROUTE_Q], kind="smell", content=b"x")


def test_vega_wraps_agent_failures() -> None:
    class Broken:
        def predict(self, *a, **k):
            raise RuntimeError("CUDA out of memory")

    with pytest.raises(DecisionProviderError):
        VegaDecisionProvider(Broken()).decide("q", [ROUTE_Q])


class StubProvider:
    def __init__(self, name, label=None, abstain=False):
        self.name, self.label, self.abstain = name, label, abstain
        self.seen = []

    def decide(self, state, questions):
        self.seen.append(state)
        return [
            DecisionAnswer(q.id, None if self.abstain else self.label, 0.5, {}, self.abstain)
            for q in questions
        ]


def test_switch_uses_laya_for_short_text_and_vega_for_long_or_unsure() -> None:
    laya, vega = StubProvider("laya", "document"), StubProvider("vega", "sql")
    switch = SwitchingDecisionProvider(laya, vega, max_fast_chars=20)
    assert switch.name == "laya+vega"
    assert switch.decide("short", [ROUTE_Q])[0].label == "document"
    assert switch.decide("y" * 21, [ROUTE_Q])[0].label == "sql"
    assert laya.seen == ["short"] and vega.seen == ["y" * 21]

    unsure = SwitchingDecisionProvider(StubProvider("laya", abstain=True), StubProvider("vega", "web"))
    assert unsure.decide("short", [ROUTE_Q])[0].label == "web"


def test_decision_router_accepts_vega() -> None:
    router = DecisionRouter(VegaDecisionProvider(FakeVegaAgent(_choice("memory", route="auto"))))
    decision = router.route("anything")
    assert decision.route is Route.MEMORY and decision.source == "vega"


def test_factory_builds_each_provider_without_loading_models() -> None:
    assert build_decision_provider(Settings(_env_file=None)) is None
    vega = build_decision_provider(Settings(_env_file=None, decision_provider="vega", vega_model="4b"))
    assert isinstance(vega, VegaDecisionProvider) and vega.model == "4b" and vega._agent is None
    both = build_decision_provider(
        Settings(_env_file=None, decision_provider="laya+vega", laya_base_url="http://localhost:8080")
    )
    assert isinstance(both, SwitchingDecisionProvider)


class Oracle:
    """Answers each case with its expected label, to check the report arithmetic."""

    def __init__(self, name, cases, wrong=0, abstain=0, fail=0):
        self.name = name
        self.plan = {}
        for i, case in enumerate(cases):
            mode = "wrong" if i < wrong else "abstain" if i < wrong + abstain else (
                "fail" if i < wrong + abstain + fail else "right"
            )
            self.plan[case.state] = (mode, case)

    def decide(self, state, questions):
        mode, case = self.plan[state]
        if mode == "fail":
            raise DecisionProviderError("down")
        other = next(o for o in case.question.labels if o != case.expected)
        label = {"right": case.expected, "wrong": other, "abstain": None}[mode]
        return [DecisionAnswer(case.question.id, label, 0.9, {}, mode == "abstain")]


def test_evaluation_reports_accuracy_coverage_and_errors() -> None:
    report = evaluate(Oracle("vega", ROUTING_CASES, wrong=1, abstain=2, fail=1), ROUTING_CASES)
    assert report.cases == 10 and report.errors == 1
    assert report.accuracy == pytest.approx(0.6)
    assert report.coverage == pytest.approx(0.7)
    assert report.selective_accuracy == pytest.approx(6 / 7)


def test_compare_providers_on_sufficiency() -> None:
    reports = compare_providers(
        [Oracle("laya", SUFFICIENCY_CASES, wrong=2), Oracle("vega", SUFFICIENCY_CASES)],
        SUFFICIENCY_CASES,
    )
    assert reports["laya"].accuracy == pytest.approx(4 / 6)
    assert reports["vega"].accuracy == 1.0
