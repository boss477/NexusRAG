from uuid import uuid4

import pytest

from app.agents import (
    DecisionSupport,
    LexicalSupport,
    Reflector,
    Verdict,
    build_reflector,
    make_reflect_node,
)
from app.agents.decisions import DecisionAnswer, DecisionProviderError
from app.config import Settings
from app.graph import GraphNodes, Status, build_graph, initial_state
from app.retrieval import SearchHit
from app.schemas.documents import DocumentChunk, Modality


def _hit(text):
    chunk = DocumentChunk(document_id=uuid4(), text=text, source="s", modality=Modality.TEXT, ordinal=0)
    return SearchHit(chunk, 1.0)


EVIDENCE = [_hit("Refunds above 500 USD are approved by the finance lead."), _hit("Qdrant listens on port 6333.")]


def test_lexical_support_and_contradiction() -> None:
    check = LexicalSupport()
    assert check.support("Qdrant listens on port 6333 [2].", EVIDENCE[1].chunk.text) == 1.0
    assert check.contradiction("Qdrant listens on port 8080.", EVIDENCE[1].chunk.text) == 1.0
    assert check.contradiction("Qdrant does not listen on port 6333.", EVIDENCE[1].chunk.text) == 0.6
    assert check.contradiction("Lunch is at noon.", EVIDENCE[1].chunk.text) == 0.0


def test_reflector_accepts_grounded_answers() -> None:
    answer = "Refunds above 500 USD are approved by the finance lead [1]. Qdrant listens on port 6333 [2]."
    result = Reflector().reflect(answer, EVIDENCE, can_retry=True)
    assert result.verdict is Verdict.ACCEPT and result.groundedness == 1.0 and result.confidence == 1.0


def test_reflector_retries_then_abstains_on_unsupported_or_contradicted() -> None:
    wrong = "Qdrant listens on port 8080 [2]."
    retry = Reflector().reflect(wrong, EVIDENCE, can_retry=True)
    assert retry.verdict is Verdict.RETRY and retry.contradictions == [wrong]
    assert "contradict" in retry.reason
    unsupported = "Invoices are paid monthly by treasury [1]."
    final = Reflector().reflect(unsupported, EVIDENCE, can_retry=False)
    assert final.verdict is Verdict.ABSTAIN and final.groundedness == 0.0
    assert Reflector().reflect(None, EVIDENCE, can_retry=False).verdict is Verdict.ABSTAIN
    with pytest.raises(ValueError):
        Reflector(min_confidence=2)


def test_decision_support_asks_both_questions_once_and_respects_abstention() -> None:
    class Provider:
        name = "vega"

        def __init__(self, abstain=False, fail=False):
            self.abstain, self.fail, self.calls = abstain, fail, 0

        def decide(self, state, questions):
            self.calls += 1
            if self.fail:
                raise DecisionProviderError("down")
            assert [q.id for q in questions] == ["supports", "contradicts"]
            return [
                DecisionAnswer("supports", "true", 0.9, {"true": 0.9, "false": 0.1}, self.abstain),
                DecisionAnswer("contradicts", "false", 0.8, {"true": 0.2, "false": 0.8}, False),
            ]

    provider = Provider()
    check = DecisionSupport(provider)
    assert check.support("claim [1]", "p") == 0.9 and check.contradiction("claim [1]", "p") == 0.2
    assert provider.calls == 1
    assert DecisionSupport(Provider(abstain=True)).support("c", "p") is None
    assert DecisionSupport(Provider(fail=True)).contradiction("c", "p") is None


def test_build_reflector_settings() -> None:
    assert build_reflector(Settings(_env_file=None, reflection_enabled=False)) is None
    assert isinstance(build_reflector(Settings(_env_file=None)).checker, LexicalSupport)
    with pytest.raises(ValueError):
        build_reflector(Settings(_env_file=None, reflection_checker="decision"))


def _nodes(answers):
    replies = iter(answers)
    return GraphNodes(
        route=lambda s: {"route": "document"},
        retrieve=lambda s: {"hits": EVIDENCE},
        grade=lambda s: {"relevant": s["hits"]},
        rewrite=lambda s: {"active_query": s["active_query"] + "+"},
        generate=lambda s: {"answer": next(replies)},
        reflect=make_reflect_node(Reflector()),
    )


def test_graph_re_retrieves_after_a_contradicted_answer() -> None:
    run = build_graph(_nodes(["Qdrant listens on port 8080 [2].", "Qdrant listens on port 6333 [2]."]))
    result = run(initial_state("Qdrant port?", max_retries=1))
    path = [e.node.value for e in result["trace"]]
    assert path.count("reflect") == 2 and "rewrite" in path
    assert result["status"] is Status.ANSWERED and result["verdict"] == "accept"
    assert result["answer"] == "Qdrant listens on port 6333 [2]."


def test_graph_abstains_when_reflection_fails_with_no_budget_left() -> None:
    result = build_graph(_nodes(["Qdrant listens on port 8080 [2]."]))(initial_state("q", max_retries=0))
    assert result["status"] is Status.ABSTAINED and result["answer"] is None
    assert result["verdict"] == "abstain" and result["citations"] == []
