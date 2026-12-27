from datetime import timedelta
from itertools import pairwise
from uuid import uuid4

import pytest

from app.agents.decisions import DecisionAnswer, DecisionProviderError
from app.evaluation.eval_set import EVAL_CASES, JUDGED, KINDS
from app.evaluation.judges import (
    METRICS,
    DecisionJudge,
    JudgeInput,
    LexicalJudge,
    LLMJudge,
    RagasJudge,
)
from app.evaluation.ragas_eval import compare_judges, evaluate_pipeline, main
from app.graph.langsmith import LangSmithSink, MemorySink, build_sink, traced_runs
from app.schemas.documents import DocumentChunk, Modality
from app.service import NexusService


def test_eval_set_is_representative() -> None:
    kinds = {case["kind"] for case in EVAL_CASES}
    assert kinds == set(KINDS)
    assert all(sum(c["kind"] == k for c in EVAL_CASES) >= 4 for k in KINDS)
    assert sum(item["faithful"] for item in JUDGED) * 2 >= len(JUDGED) // 2


def test_lexical_judge_scores_supported_and_unsupported_answers() -> None:
    judge = LexicalJudge()
    good = judge.judge(JudgeInput("Who approves refunds above 500 USD?",
                                  "Refunds above 500 USD are approved by the finance lead.",
                                  ("Refunds above 500 USD are approved by the finance lead.",),
                                  "Refunds above 500 USD are approved by the finance lead."))
    assert good == {"faithfulness": 1.0, "answer_relevancy": pytest.approx(good["answer_relevancy"]),
                    "context_precision": 1.0, "context_recall": 1.0}
    bad = judge.judge(JudgeInput("Who approves refunds?", "The chief executive does.", ("Parking is free.",)))
    assert bad["faithfulness"] == 0.0 and bad["context_recall"] is None


class FakeProvider:
    name = "laya"

    def __init__(self, p_true: float, abstain: tuple[str, ...] = (), fail: bool = False) -> None:
        self.p_true, self.abstain, self.fail = p_true, abstain, fail
        self.states: list[str] = []

    def decide(self, state, questions):
        if self.fail:
            raise DecisionProviderError("down")
        self.states.append(state)
        return [DecisionAnswer(q.id, None if q.id in self.abstain else "true", self.p_true,
                               {"true": self.p_true, "false": 1 - self.p_true}, q.id in self.abstain)
                for q in questions]


def test_decision_judge_uses_true_probability_and_keeps_abstentions_out() -> None:
    provider = FakeProvider(0.8, abstain=("context_precision",))
    scores = DecisionJudge(provider).judge(JudgeInput("q", "a", ("p",), "r"))
    assert scores == {"faithfulness": 0.8, "answer_relevancy": 0.8, "context_precision": None, "context_recall": 0.8}
    assert "Passages:\n[1] p" in provider.states[0]
    no_reference = DecisionJudge(FakeProvider(0.3)).judge(JudgeInput("q", "a", ("p",)))
    assert no_reference["context_recall"] is None


def test_llm_judge_parses_json_and_rejects_bad_output() -> None:
    judge = LLMJudge(lambda prompt: 'Sure: {"faithfulness": 0.9, "answer_relevancy": 1.4, "context_recall": null}')
    assert judge.judge(JudgeInput("q", "a", ("p",))) == {
        "faithfulness": 0.9, "answer_relevancy": 1.0, "context_precision": None, "context_recall": None}
    with pytest.raises(DecisionProviderError):
        LLMJudge(lambda prompt: "no idea").judge(JudgeInput("q", "a", ("p",)))


def test_ragas_judge_maps_columns_without_the_package() -> None:
    rows = []

    def fake_evaluate(batch):
        rows.extend(batch)
        return [{"faithfulness": 0.7, "answer_relevancy": float("nan"),
                 "llm_context_precision_with_reference": 0.5, "context_recall": 1.0}]

    scores = RagasJudge(evaluate=fake_evaluate).judge(JudgeInput("q", "a", ("p",), "r"))
    assert scores == {"faithfulness": 0.7, "answer_relevancy": None, "context_precision": 0.5, "context_recall": 1.0}
    assert rows[0]["retrieved_contexts"] == ["p"] and rows[0]["user_input"] == "q"


def test_pipeline_report_covers_kinds_and_abstention() -> None:
    report = evaluate_pipeline(LexicalJudge())
    assert report.cases == len(EVAL_CASES)
    assert report.abstained_when_unanswerable == 1.0
    assert report.overall["faithfulness"] == 1.0
    assert {"fact", "numeric", "multi_hop"} <= set(report.by_kind)


def test_compare_judges_counts_agreement_coverage_and_errors() -> None:
    always_yes = DecisionJudge(FakeProvider(0.9))
    failing = DecisionJudge(FakeProvider(0.9, fail=True))
    lexical, yes, down = compare_judges([LexicalJudge(), always_yes, failing])
    assert lexical.faithfulness_agreement >= 0.75 and lexical.coverage == 1.0
    faithful_share = sum(i["faithful"] for i in JUDGED) / len(JUDGED)
    assert yes.faithfulness_agreement == pytest.approx(round(faithful_share, 4))
    assert down.errors == len(JUDGED) and down.coverage == 0.0


def test_cli_prints_both_reports(capsys) -> None:
    assert main([]) == 0
    out = capsys.readouterr().out
    assert '"pipeline"' in out and '"judges"' in out


class FakeClient:
    def __init__(self) -> None:
        self.runs: list[dict] = []

    def create_run(self, **kwargs) -> None:
        self.runs.append(kwargs)


def _service(sink) -> NexusService:
    service = NexusService(sink=sink)
    service.index([DocumentChunk(document_id=uuid4(), text="Qdrant listens on port 6333 for HTTP.",
                                 source="qdrant.md", modality=Modality.TEXT, ordinal=0)])
    return service


def test_every_graph_run_becomes_a_parent_with_node_children() -> None:
    client = FakeClient()
    _service(LangSmithSink(client, project="tests")).ask("Which port does Qdrant use for HTTP?")
    parent, *children = client.runs
    assert parent["run_type"] == "chain" and parent["project_name"] == "tests"
    assert parent["outputs"]["status"] == "answered"
    assert [c["name"] for c in children][:3] == ["route", "retrieve", "grade"]
    assert {c["parent_run_id"] for c in children} == {parent["id"]}
    assert any(c["run_type"] == "retriever" for c in children)
    for earlier, later in pairwise(children):
        assert later["start_time"] == earlier["end_time"]
    assert children[-1]["end_time"] - parent["start_time"] <= parent["end_time"] - parent["start_time"] + timedelta(milliseconds=1)


def test_a_failing_sink_never_breaks_an_answer() -> None:
    class Broken:
        def record(self, run):
            raise ConnectionError("LangSmith is down")

    assert _service(Broken()).ask("Which port does Qdrant use for HTTP?").status == "answered"


def test_graph_errors_are_recorded_and_reraised() -> None:
    sink = MemorySink()

    def boom(state):
        raise ValueError("bad node")

    with pytest.raises(ValueError):
        traced_runs(boom, sink)({"query": "q"})
    assert sink.runs[0].error == "ValueError: bad node"


def test_tracing_is_off_unless_configured() -> None:
    from app.config import Settings

    assert build_sink(Settings()) is None
    assert build_sink(Settings(langchain_tracing_v2=True)) is None
    assert isinstance(build_sink(Settings(langchain_tracing_v2=True, langchain_api_key="k")), LangSmithSink)
    assert traced_runs(len, None) is len
    assert METRICS[0] == "faithfulness"
