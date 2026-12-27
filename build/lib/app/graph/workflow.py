"""Compile the agentic RAG loop as a LangGraph state machine."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from app.graph.state import (
    START_NODE,
    TRANSITIONS,
    Node,
    RAGState,
    Status,
    can_retry,
    check_transition,
    consume_retry,
)
from app.graph.tracing import NodeFn, traced


@dataclass(frozen=True)
class GraphNodes:
    """The pluggable steps of the loop. Each takes the state and returns an update."""

    route: NodeFn
    retrieve: NodeFn
    grade: NodeFn
    rewrite: NodeFn
    generate: NodeFn
    web_search: NodeFn | None = None  # optional fallback once the retry budget is spent
    reflect: NodeFn | None = None  # optional groundedness check after generation


def _after_grade(has_web: bool) -> Callable[[RAGState], str]:
    def decide(state: RAGState) -> str:
        if state.get("relevant"):
            target = Node.GENERATE
        elif can_retry(state):
            target = Node.REWRITE
        elif has_web and not state.get("web_searched"):
            target = Node.WEB_SEARCH
        else:
            target = Node.FINISH
        check_transition(Node.GRADE, target)
        return target.value

    return decide


def _after_reflect(state: RAGState) -> str:
    target = Node.REWRITE if state.get("verdict") == "retry" and can_retry(state) else Node.FINISH
    check_transition(Node.REFLECT, target)
    return target.value


def _rewrite(fn: NodeFn) -> NodeFn:
    def run(state: RAGState) -> dict[str, Any]:
        spent = consume_retry(state)
        return {**dict(fn(state) or {}), **spent}

    return run


def _finish(state: RAGState) -> Mapping[str, Any]:
    status = Status.ANSWERED if state.get("answer") else Status.ABSTAINED
    return {"status": status}


def build_graph(nodes: GraphNodes, *, recursion_limit: int = 50) -> Callable[[RAGState], RAGState]:
    """Return a callable that runs one query through the compiled graph."""
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError as exc:  # pragma: no cover - langgraph is a core dependency
        raise RuntimeError("langgraph is required to build the NexusRAG graph") from exc

    steps: dict[Node, NodeFn] = {
        Node.ROUTE: nodes.route,
        Node.RETRIEVE: nodes.retrieve,
        Node.GRADE: nodes.grade,
        Node.REWRITE: _rewrite(nodes.rewrite),
        Node.GENERATE: nodes.generate,
        Node.FINISH: _finish,
    }
    if nodes.web_search is not None:
        steps[Node.WEB_SEARCH] = nodes.web_search
    if nodes.reflect is not None:
        steps[Node.REFLECT] = nodes.reflect
    graph = StateGraph(RAGState)
    for node, fn in steps.items():
        graph.add_node(node.value, traced(node, fn))

    graph.add_edge(START, START_NODE.value)
    for source, targets in TRANSITIONS.items():
        if source not in steps:
            continue
        active = [target for target in targets if target in steps]
        if source is Node.GRADE:
            graph.add_conditional_edges(
                source.value,
                _after_grade(Node.WEB_SEARCH in steps),
                {target.value: target.value for target in active},
            )
        elif source is Node.REFLECT:
            graph.add_conditional_edges(
                source.value, _after_reflect, {target.value: target.value for target in active}
            )
        elif source is Node.GENERATE:
            target = Node.REFLECT if Node.REFLECT in steps else Node.FINISH
            graph.add_edge(source.value, target.value)
        elif source is Node.FINISH:
            graph.add_edge(source.value, END)
        else:
            (target,) = active
            graph.add_edge(source.value, target.value)
    compiled = graph.compile()

    def run(state: RAGState) -> RAGState:
        return compiled.invoke(state, config={"recursion_limit": recursion_limit})

    run.graph = compiled  # type: ignore[attr-defined]
    return run
