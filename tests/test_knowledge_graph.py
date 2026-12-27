import sqlite3
from uuid import uuid4

import pytest

from app.agents.router import Route, RuleBasedRouter
from app.retrieval.keyword import KeywordIndex
from app.retrieval.knowledge_graph import (
    KnowledgeGraph,
    Triple,
    extract_entities,
    extract_triples,
    make_graph_search,
)
from app.schemas.documents import DocumentChunk, Modality
from app.service import NexusService

ORG = {
    "owns": "The Payments team owns the Billing Service.",
    "priya": "Priya Raman manages the Payments team.",
    "ana": "Ana Silva manages the Search team.",
    "ben": "Ben Okafor manages the Mobile team.",
    "chen": "Chen Wei manages the Data team.",
    "search": "The Search team owns the Ranking Service.",
    "deps": "The Billing Service depends on Qdrant and Redis.",
    "omar": "Priya Raman reports to Omar Haddad.",
    "parking": "Parking is free on Fridays.",
}

JOINS = [
    ("Who manages the team that owns the Billing Service?", {"owns", "priya"}),
    ("Who manages the team that owns the Ranking Service?", {"search", "ana"}),
    ("How is Omar Haddad connected to the Billing Service?", {"owns", "priya", "omar"}),
]


def _build() -> list[DocumentChunk]:
    return [DocumentChunk(document_id=uuid4(), text=text, source=f"{key}.md", modality=Modality.TEXT,
                          ordinal=0, metadata={"key": key}) for key, text in ORG.items()]


CHUNKS = _build()


def _chunks() -> list[DocumentChunk]:
    return list(CHUNKS)


@pytest.fixture
def graph() -> KnowledgeGraph:
    kg = KnowledgeGraph()
    kg.add(_chunks())
    return kg


def test_entities_and_triples() -> None:
    assert [e[0] for e in extract_entities("In March, Bank of America hired Lena Ortiz.")] == [
        "Bank of America", "Lena Ortiz"]
    assert [(t.subject, t.relation, t.object) for t in extract_triples(ORG["deps"])] == [
        ("Billing Service", "depends on", "Qdrant"), ("Billing Service", "depends on", "Redis")]
    assert extract_triples("Parking is free on Fridays.") == []


def test_finds_named_entities_without_overlaps(graph) -> None:
    assert graph.find_entities("Who manages the team that owns the billing service?") == ["billing service"]
    assert graph.find_entities("Is Omar Haddad above Priya Raman?") == ["omar haddad", "priya raman"]


def test_two_entities_use_the_shortest_path(graph) -> None:
    path = graph.shortest_path("omar haddad", "billing service")
    assert [(e.source, e.relation, e.target) for e in path] == [
        ("priya raman", "reports to", "omar haddad"),
        ("priya raman", "manages", "payments"),
        ("payments", "owns", "billing service"),
    ]
    assert graph.shortest_path("omar haddad", "billing service", max_hops=2) is None


@pytest.mark.parametrize("question,needed", JOINS)
def test_graph_finds_every_passage_a_join_needs(graph, question, needed) -> None:
    hits = graph.search(question, k=len(needed))
    assert {h.chunk.metadata["key"] for h in hits} == needed
    assert all("graph_path" in h.chunk.metadata for h in hits)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_graph_beats_keyword_search_on_joins(graph) -> None:
    keyword = KeywordIndex(sqlite3.connect(":memory:"))
    keyword.upsert(_chunks())

    def recall(search) -> float:
        return sum(len(needed & {h.chunk.metadata["key"] for h in search(q, len(needed))}) / len(needed)
                   for q, needed in JOINS) / len(JOINS)

    assert recall(graph.search) == 1.0
    assert recall(keyword.search) < recall(graph.search)


def test_graph_hits_are_fused_with_keyword_hits(graph) -> None:
    keyword = KeywordIndex(sqlite3.connect(":memory:"))
    keyword.upsert(_chunks())
    assert graph.search("Is parking free on Fridays?") == []
    search = make_graph_search(graph, keyword.search)
    assert search("Is parking free on Fridays?", 1)[0].chunk.metadata["key"] == "parking"
    joined = search("Who manages the team that owns the Billing Service?", 5)
    keys = [h.chunk.metadata["key"] for h in joined]
    assert keys[:2] == ["owns", "priya"]  # found by both retrievers, so fused first
    assert sum("graph_path" not in h.chunk.metadata for h in joined) <= 1  # at most one keyword-only extra
    assert make_graph_search(graph)("Is parking free on Fridays?", 3) == []


def test_reindexing_a_chunk_replaces_its_edges() -> None:
    kg = KnowledgeGraph()
    chunk = _chunks()[0]
    assert kg.add([chunk]) == 1
    kg.add([chunk.model_copy(update={"text": "The Mobile team owns the Billing Service."})])
    assert [e.source for _, e in kg._neighbours("billing service")] == ["mobile"]


def test_custom_extractor_plugs_in() -> None:
    kg = KnowledgeGraph(extractor=lambda text: [Triple("Alpha", "feeds", "Beta", text)])
    kg.add(_chunks()[:1])
    assert kg.find_entities("What feeds Beta?") == ["beta"]
    assert kg.search("What feeds Beta?")[0].chunk.metadata["graph_path"] == "Alpha -[feeds]- Beta"


@pytest.mark.parametrize("query", [
    "Who manages the team that owns the Billing Service?",
    "Which services depend on Redis?",
    "Who does Priya Raman report to?",
    "How is Omar Haddad connected to the Billing Service?",
])
def test_router_sends_join_questions_to_the_graph(query) -> None:
    assert RuleBasedRouter().route(query).route is Route.GRAPH


def test_router_keeps_other_routes() -> None:
    router = RuleBasedRouter()
    assert router.route("How many orders did we ship per month?").route is Route.SQL
    assert router.route("What does the onboarding policy say about laptops?").route is Route.DOCUMENT


def test_service_answers_a_join_with_both_citations() -> None:
    service = NexusService()
    service.index(_chunks())
    answer = service.ask("Who manages the team that owns the Billing Service?")
    assert answer.route == "graph" and answer.status == "answered"
    assert "Priya Raman" in answer.answer
    assert {c.source for c in answer.citations} >= {"owns.md", "priya.md"}
