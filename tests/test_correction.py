from uuid import uuid4

from app.agents import (
    CorrectiveGrader,
    GradeThresholds,
    LexicalGrader,
    SentenceCorrector,
    make_grade_node,
    split_sentences,
)
from app.graph import GraphNodes, Status, build_graph, initial_state
from app.retrieval import SearchHit
from app.schemas.documents import CitationLocation, DocumentChunk, Modality


def _hit(text: str) -> SearchHit:
    chunk = DocumentChunk(
        document_id=uuid4(), text=text, source="handbook.pdf", modality=Modality.PDF, ordinal=3,
        citation=CitationLocation(page=7), metadata={"section": "refunds"},
    )
    return SearchHit(chunk=chunk, score=0.4)


class ByKeyword:
    """Scores 1.0 for sentences with the keyword, 0.5 for 'It ...' sentences, 0.0 otherwise."""

    name = "keyword"

    def __init__(self, keyword, unsure=False):
        self.keyword, self.unsure = keyword, unsure

    def score(self, query, passage):
        if self.unsure:
            return None
        if self.keyword in passage.lower():
            return 1.0
        return 0.5 if passage.startswith("It ") else 0.0


def _corrector(keyword="refund", **kwargs):
    return SentenceCorrector(CorrectiveGrader([ByKeyword(keyword, **kwargs)]), min_keep_chars=10)


def test_split_sentences_handles_punctuation_and_lines() -> None:
    assert split_sentences("One. Two? Three!\nFour") == ["One.", "Two?", "Three!", "Four"]


def test_corrector_removes_unsupported_sentences_and_keeps_citation() -> None:
    hit = _hit(
        "The office opens at nine. Refunds above 500 USD need the finance lead. "
        "It takes up to ten days. Parking is free on Fridays."
    )
    result = _corrector().correct("who approves refunds", hit)
    assert not result.fallback and (result.kept, result.total) == (2, 4)
    chunk = result.hit.chunk
    assert chunk.text == "Refunds above 500 USD need the finance lead. It takes up to ten days."
    assert chunk.chunk_id == hit.chunk.chunk_id and chunk.citation.page == 7
    assert chunk.metadata == {"section": "refunds", "corrected": "sentences", "kept_sentences": "2/4"}


def test_corrector_drops_chunk_with_no_supported_sentence() -> None:
    result = _corrector().correct("refunds", _hit("The office opens at nine. Parking is free."))
    assert result.hit is None and result.reason == "no sentence supports the query"


def test_corrector_keeps_full_chunk_when_grading_cannot_help() -> None:
    single = _corrector().correct("refunds", _hit("Refunds take ten days to process overall."))
    assert single.fallback and single.hit.chunk.metadata["corrected"] == "fallback"

    unsure = _corrector(unsure=True).correct("refunds", _hit("A refund. Another line."))
    assert unsure.fallback and "could be graded" in unsure.reason

    short = SentenceCorrector(CorrectiveGrader([ByKeyword("refund")]), min_keep_chars=200)
    result = short.correct("refunds", _hit("Refund ok. Unrelated text here."))
    assert result.fallback and result.hit.chunk.text == "Refund ok. Unrelated text here."

    many = SentenceCorrector(CorrectiveGrader([ByKeyword("refund")]), max_sentences=2)
    assert many.correct("refunds", _hit("A. B. Refund C.")).fallback


def test_grade_node_with_corrector_turns_ambiguous_chunks_into_evidence() -> None:
    grader = CorrectiveGrader([LexicalGrader()], GradeThresholds(relevant=0.99, irrelevant=0.1))
    corrector = SentenceCorrector(
        CorrectiveGrader([LexicalGrader()], GradeThresholds(relevant=0.7, irrelevant=0.1)),
        min_keep_chars=10,
    )
    hits = [_hit("Finance lead approves refunds. The canteen serves lunch at noon.")]
    nodes = GraphNodes(
        route=lambda s: {"route": "document"},
        retrieve=lambda s: {"hits": hits},
        grade=make_grade_node(grader, corrector),
        rewrite=lambda s: {},
        generate=lambda s: {"answer": s["relevant"][0].chunk.text},
    )
    result = build_graph(nodes)(initial_state("does the finance lead approve refunds quickly", max_retries=0))
    assert result["status"] is Status.ANSWERED
    assert result["answer"] == "Finance lead approves refunds."
    assert result["ambiguous"] == []
