from uuid import uuid4

import pytest

from app.agents import (
    Citation,
    ExtractiveGenerator,
    LLMGenerator,
    build_context,
    build_generator,
    ground,
    make_generate_node,
)
from app.config import Settings
from app.graph import GraphNodes, Status, build_graph, initial_state
from app.retrieval import SearchHit
from app.schemas.documents import CitationLocation, DocumentChunk, Modality


def _hit(text, source="handbook.pdf", modality=Modality.PDF, **loc):
    chunk = DocumentChunk(
        document_id=uuid4(), text=text, source=source, modality=modality, ordinal=0,
        citation=CitationLocation(**loc),
    )
    return SearchHit(chunk, 1.0)


HITS = [
    _hit("Refunds above 500 USD are approved by the finance lead.", page=7),
    _hit("The all-hands is recorded every Friday.", source="allhands.mp4", modality=Modality.VIDEO,
         start_second=750, end_second=765),
]


def test_context_numbers_passages_within_budget() -> None:
    context = build_context(HITS, max_chars=70)
    assert context.prompt_block.startswith("[1] Refunds above")
    assert len(context.hits) == 1
    with pytest.raises(ValueError):
        build_context(HITS, max_chars=0)


def test_ground_builds_citations_from_metadata_and_drops_uncited_text() -> None:
    reply = (
        "The finance lead approves refunds above 500 USD [1]. "
        "This is standard everywhere. "
        "Meetings are recorded [2][9]."
    )
    answer = ground(reply, build_context(HITS))
    assert answer.text == "The finance lead approves refunds above 500 USD [1]. Meetings are recorded [2]."
    assert answer.dropped_sentences == 1 and answer.invalid_markers == 1
    first, second = answer.citations
    assert first.label() == "handbook.pdf, page 7"
    assert second.label() == "allhands.mp4, 00:12:30-00:12:45"
    assert first.chunk_id == str(HITS[0].chunk.chunk_id)


def test_ground_abstains_on_insufficient_or_uncited_replies() -> None:
    context = build_context(HITS)
    assert ground("INSUFFICIENT", context).abstained
    assert ground("", context).abstained
    made_up = ground("The answer is 42 [7].", context)
    assert made_up.abstained and made_up.invalid_markers == 1


def test_llm_generator_restricts_the_prompt_to_verified_context() -> None:
    seen = {}

    def complete(prompt):
        seen["prompt"] = prompt
        return "The finance lead does [1]."

    answer = LLMGenerator(complete).generate("Who approves refunds?", HITS[:1])
    assert "[1] Refunds above 500 USD" in seen["prompt"] and "only the numbered passages" in seen["prompt"]
    assert answer.text == "The finance lead does [1]." and answer.citations[0].page == 7
    assert LLMGenerator(complete).generate("q", []).abstained


def test_extractive_generator_cites_matching_sentences() -> None:
    answer = ExtractiveGenerator().generate("Who approves refunds above 500 USD?", HITS)
    assert answer.text == "Refunds above 500 USD are approved by the finance lead [1]."
    assert [c.marker for c in answer.citations] == [1]
    assert ExtractiveGenerator().generate("weather in Oslo", HITS).abstained


def test_web_citation_uses_title() -> None:
    web = _hit("Qdrant 1.14 was released.", source="https://example.org/r", modality=Modality.WEB)
    web = SearchHit(web.chunk.model_copy(update={"metadata": {"title": "Release notes"}}), 1.0)
    assert Citation.from_hit(1, web).label() == "Release notes"


def test_generate_node_answers_inside_the_graph() -> None:
    nodes = GraphNodes(
        route=lambda s: {"route": "document"},
        retrieve=lambda s: {"hits": HITS},
        grade=lambda s: {"relevant": s["hits"][:1]},
        rewrite=lambda s: {},
        generate=make_generate_node(build_generator(Settings(_env_file=None))),
    )
    result = build_graph(nodes)(initial_state("Who approves refunds above 500 USD?"))
    assert result["status"] is Status.ANSWERED
    assert result["citations"][0].label() == "handbook.pdf, page 7"
