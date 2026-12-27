"""Typed LangGraph state, allowed transitions and the retry budget."""

from __future__ import annotations

import operator
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Annotated, Any, TypedDict

from app.retrieval.semantic import SearchHit


class Node(StrEnum):
    ROUTE = "route"
    RETRIEVE = "retrieve"
    GRADE = "grade"
    REWRITE = "rewrite"
    GENERATE = "generate"
    WEB_SEARCH = "web_search"
    REFLECT = "reflect"
    FINISH = "finish"


class Status(StrEnum):
    RUNNING = "running"
    ANSWERED = "answered"
    ABSTAINED = "abstained"


START_NODE = Node.ROUTE

# Every edge the graph may take. The workflow is built from this table, and tests check
# that the compiled graph adds no edge outside it. The web-search and reflect edges exist only
# when those optional nodes are configured; without reflection, generate goes straight to finish.
TRANSITIONS: dict[Node, frozenset[Node]] = {
    Node.ROUTE: frozenset({Node.RETRIEVE}),
    Node.RETRIEVE: frozenset({Node.GRADE}),
    Node.GRADE: frozenset({Node.GENERATE, Node.REWRITE, Node.WEB_SEARCH, Node.FINISH}),
    Node.REWRITE: frozenset({Node.RETRIEVE}),
    Node.GENERATE: frozenset({Node.REFLECT, Node.FINISH}),
    Node.REFLECT: frozenset({Node.REWRITE, Node.FINISH}),
    Node.WEB_SEARCH: frozenset({Node.GRADE}),
    Node.FINISH: frozenset(),
}


class InvalidTransitionError(ValueError):
    """Raised when a node tries to move to a node it has no edge to."""


class RetryBudgetExceededError(RuntimeError):
    """Raised when a retry is requested after the budget is spent."""


def check_transition(source: Node, target: Node) -> None:
    if target not in TRANSITIONS[source]:
        raise InvalidTransitionError(f"no transition from {source} to {target}")


@dataclass(frozen=True)
class NodeTrace:
    """One node execution: which node ran, how long it took and what it changed."""

    node: Node
    duration_ms: float
    updated: tuple[str, ...]
    detail: dict[str, str] = field(default_factory=dict)


class RAGState(TypedDict, total=False):
    query: str
    active_query: str
    route: str | None
    route_confidence: float | None
    route_reason: str | None
    hits: list[SearchHit]
    relevant: list[SearchHit]
    ambiguous: list[SearchHit]
    answer: str | None
    citations: list[Any]
    verdict: str | None
    confidence: float | None
    retries: int
    max_retries: int
    web_searched: bool
    status: Status
    trace: Annotated[list[NodeTrace], operator.add]


STATE_KEYS = frozenset(RAGState.__annotations__)


def initial_state(query: str, *, max_retries: int = 2) -> RAGState:
    if not query.strip():
        raise ValueError("query must be non-empty")
    if max_retries < 0:
        raise ValueError("max_retries must not be negative")
    return RAGState(
        query=query,
        active_query=query,
        route=None,
        route_confidence=None,
        route_reason=None,
        hits=[],
        relevant=[],
        ambiguous=[],
        answer=None,
        citations=[],
        verdict=None,
        confidence=None,
        retries=0,
        max_retries=max_retries,
        web_searched=False,
        status=Status.RUNNING,
        trace=[],
    )


def can_retry(state: RAGState) -> bool:
    return state.get("retries", 0) < state.get("max_retries", 0)


def consume_retry(state: RAGState) -> dict[str, Any]:
    """Return the update that spends one retry, or raise if none are left."""
    if not can_retry(state):
        raise RetryBudgetExceededError(
            f"retry budget of {state.get('max_retries', 0)} is spent"
        )
    return {"retries": state.get("retries", 0) + 1}
