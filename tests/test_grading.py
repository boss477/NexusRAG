from uuid import uuid4

import pytest

from app.agents import (
    CorrectiveGrader,
    DecisionGrader,
    Grade,
    GradeThresholds,
    LexicalGrader,
    LLMGrader,
    build_grader,
    make_grade_node,
)
from app.agents.decisions import DecisionAnswer, DecisionProviderError
from app.config import Settings
from app.graph import GraphNodes, Status, build_graph, initial_state
from app.retrieval import SearchHit
from app.schemas.documents import DocumentChunk, Modality


def _hit(text: str) -> SearchHit:
    chunk = DocumentChunk(document_id=uuid4(), text=text, source="s", modality=Modality.TEXT, ordinal=0)
    return SearchHit(chunk=chunk, score=1.0)


class FixedGrader:
    def __init__(self, name, value=None, error=None):
        self.name, self.value, self.error = name, value, error
        self.calls = 0

    def score(self, query, passage):
        self.calls += 1
        if self.error:
            from app.agents.grading import GraderError

            raise GraderError(self.error)
        return self.value


def test_thresholds_classify_and_validate() -> None:
    t = GradeThresholds(relevant=0.7, irrelevant=0.3)
    assert [t.classify(s) for s in (0.9, 0.7, 0.5, 0.3, 0.0)] == [
        Grade.RELEVANT, Grade.RELEVANT, Grade.AMBIGUOUS, Grade.IRRELEVANT, Grade.IRRELEVANT,
    ]
    with pytest.raises(ValueError):
        GradeThresholds(relevant=0.3, irrelevant=0.5)


def test_lexical_grader_measures_query_term_coverage() -> None:
    grader = LexicalGrader()
    assert grader.score("Qdrant port number", "Qdrant listens on port 6333 for HTTP.") == pytest.approx(2 / 3)
    assert grader.score("refund approval", "Office hours are 9 to 5.") == 0.0
    assert grader.score("what is the", "anything") is None


def test_chain_falls_through_failures_and_abstentions() -> None:
    broken, unsure, decides = FixedGrader("laya", error="timeout"), FixedGrader("vega"), FixedGrader("llm", 0.9)
    (graded,) = CorrectiveGrader([broken, unsure, decides]).grade("q", [_hit("text")])
    assert graded.grade is Grade.RELEVANT and graded.source == "llm"
    assert graded.reason == "laya failed (timeout); vega abstained; llm scored 0.90"


def test_chain_marks_ambiguous_when_nobody_decides() -> None:
    (graded,) = CorrectiveGrader([FixedGrader("vega")]).grade("q", [_hit("text")])
    assert graded.grade is Grade.AMBIGUOUS and graded.score is None


def test_decision_grader_reads_p_true_and_respects_abstention() -> None:
    class Provider:
        name = "laya"

        def __init__(self, p, abstain=False, fail=False):
            self.p, self.abstain, self.fail = p, abstain, fail

        def decide(self, state, questions):
            if self.fail:
                raise DecisionProviderError("down")
            assert state.startswith("Question: q\nPassage: ")
            probs = {"true": self.p, "false": 1 - self.p}
            return [DecisionAnswer("relevant", None if self.abstain else "true", self.p, probs, self.abstain)]

    assert DecisionGrader(Provider(0.8)).score("q", "p") == pytest.approx(0.8)
    assert DecisionGrader(Provider(0.8, abstain=True)).score("q", "p") is None
    (graded,) = CorrectiveGrader([DecisionGrader(Provider(0, fail=True)), LexicalGrader()]).grade(
        "q refund", [_hit("refund policy")]
    )
    assert graded.source == "lexical" and graded.reason.startswith("laya failed")


def test_llm_grader_parses_scores_and_rejects_bad_replies() -> None:
    from app.agents.grading import GraderError

    assert LLMGrader(lambda prompt: "0.85").score("q", "p") == pytest.approx(0.85)
    assert LLMGrader(lambda prompt: "Score: 1").score("q", "p") == 1.0
    for reply in ("not sure", "7"):
        with pytest.raises(GraderError):
            LLMGrader(lambda prompt, r=reply: r).score("q", "p")

    def boom(prompt):
        raise ConnectionError("rate limited")

    with pytest.raises(GraderError):
        LLMGrader(boom).score("q", "p")


def test_build_grader_orders_decision_llm_lexical() -> None:
    grader = build_grader(Settings(_env_file=None), llm=lambda p: "0.5")
    assert [g.name for g in grader.graders] == ["llm", "lexical"]
    with pytest.raises(ValueError):
        build_grader(Settings(_env_file=None, grader="decision"))
    full = build_grader(
        Settings(_env_file=None, grader="decision", decision_provider="vega", grade_relevant_threshold=0.8)
    )
    assert [g.name for g in full.graders] == ["vega", "lexical"]
    assert full.thresholds.relevant == 0.8


def test_grade_node_routes_the_graph() -> None:
    hits = [_hit("Qdrant listens on port 6333."), _hit("Qdrant is written in Rust."), _hit("Lunch menu.")]
    nodes = GraphNodes(
        route=lambda s: {"route": "document"},
        retrieve=lambda s: {"hits": hits},
        grade=make_grade_node(CorrectiveGrader([LexicalGrader()])),
        rewrite=lambda s: {},
        generate=lambda s: {"answer": " ".join(h.chunk.text for h in s["relevant"])},
    )
    result = build_graph(nodes)(initial_state("Qdrant port", max_retries=0))
    assert result["status"] is Status.ANSWERED
    assert [h.chunk.text for h in result["relevant"]] == ["Qdrant listens on port 6333."]
    assert [h.chunk.text for h in result["ambiguous"]] == ["Qdrant is written in Rust."]
