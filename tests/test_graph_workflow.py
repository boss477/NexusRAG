from uuid import uuid4

from app.graph import TRANSITIONS, GraphNodes, Node, Status, build_graph, initial_state
from app.retrieval import SearchHit
from app.schemas.documents import DocumentChunk, Modality


def _hit(text: str) -> SearchHit:
    chunk = DocumentChunk(document_id=uuid4(), text=text, source="s", modality=Modality.TEXT, ordinal=0)
    return SearchHit(chunk=chunk, score=1.0)


def _nodes(relevant_on_attempt: int | None) -> GraphNodes:
    def grade(state):
        found = relevant_on_attempt is not None and state["retries"] >= relevant_on_attempt
        return {"relevant": list(state["hits"]) if found else []}

    return GraphNodes(
        route=lambda state: {"route": "document"},
        retrieve=lambda state: {"hits": [_hit(state["active_query"])]},
        grade=grade,
        rewrite=lambda state: {"active_query": state["active_query"] + " (rewritten)"},
        generate=lambda state: {"answer": "grounded answer"},
    )


def _path(state) -> list[str]:
    return [entry.node.value for entry in state["trace"]]


def test_graph_answers_on_first_pass() -> None:
    result = build_graph(_nodes(relevant_on_attempt=0))(initial_state("q"))
    assert result["status"] is Status.ANSWERED
    assert _path(result) == ["route", "retrieve", "grade", "generate", "finish"]


def test_graph_rewrites_then_answers() -> None:
    result = build_graph(_nodes(relevant_on_attempt=1))(initial_state("q", max_retries=2))
    assert result["status"] is Status.ANSWERED
    assert result["retries"] == 1
    assert result["active_query"] == "q (rewritten)"
    assert _path(result) == [
        "route", "retrieve", "grade", "rewrite", "retrieve", "grade", "generate", "finish",
    ]


def test_graph_abstains_when_retries_run_out() -> None:
    result = build_graph(_nodes(relevant_on_attempt=None))(initial_state("q", max_retries=2))
    assert result["status"] is Status.ABSTAINED
    assert result["retries"] == 2 and result["answer"] is None
    assert _path(result).count("rewrite") == 2


def _internal_edges(run) -> set[tuple[str, str]]:
    names = {n.value for n in Node}
    return {
        (edge.source, edge.target)
        for edge in run.graph.get_graph().edges
        if edge.source in names and edge.target in names
    }


def test_compiled_edges_stay_inside_transition_table() -> None:
    allowed = {(s.value, t.value) for s, targets in TRANSITIONS.items() for t in targets}
    optional = {(s, t) for s, t in allowed if {"web_search", "reflect"} & {s, t}}
    assert _internal_edges(build_graph(_nodes(relevant_on_attempt=0))) == allowed - optional
    base = _nodes(relevant_on_attempt=0).__dict__
    full = GraphNodes(**{**base, "web_search": lambda s: {}, "reflect": lambda s: {"verdict": "accept"}})
    assert _internal_edges(build_graph(full)) == allowed - {("generate", "finish")}
