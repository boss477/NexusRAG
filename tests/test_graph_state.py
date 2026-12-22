from uuid import uuid4

import pytest

from app.graph import (
    TRANSITIONS,
    InvalidTransitionError,
    Node,
    RetryBudgetExceededError,
    Status,
    can_retry,
    check_transition,
    consume_retry,
    initial_state,
    traced,
)
from app.retrieval import SearchHit
from app.schemas.documents import DocumentChunk, Modality


def _hit(text: str) -> SearchHit:
    chunk = DocumentChunk(document_id=uuid4(), text=text, source="s", modality=Modality.TEXT, ordinal=0)
    return SearchHit(chunk=chunk, score=1.0)


def test_initial_state_is_typed_and_validated() -> None:
    state = initial_state("what is rrf?", max_retries=1)
    assert state["active_query"] == "what is rrf?"
    assert state["retries"] == 0 and state["status"] is Status.RUNNING
    with pytest.raises(ValueError):
        initial_state("   ")
    with pytest.raises(ValueError):
        initial_state("q", max_retries=-1)


def test_transitions_are_closed_and_checked() -> None:
    every_target = set().union(*TRANSITIONS.values())
    assert every_target <= set(TRANSITIONS)
    check_transition(Node.GRADE, Node.REWRITE)
    with pytest.raises(InvalidTransitionError):
        check_transition(Node.GENERATE, Node.RETRIEVE)


def test_retry_budget_is_bounded() -> None:
    state = initial_state("q", max_retries=1)
    assert can_retry(state)
    state.update(consume_retry(state))
    assert state["retries"] == 1 and not can_retry(state)
    with pytest.raises(RetryBudgetExceededError):
        consume_retry(state)


def test_traced_node_records_output_and_rejects_unknown_keys() -> None:
    node = traced(Node.RETRIEVE, lambda state: {"hits": [_hit("a"), _hit("b")]})
    update = node(initial_state("q"))
    (entry,) = update["trace"]
    assert entry.node is Node.RETRIEVE
    assert entry.updated == ("hits",) and entry.detail == {"hits": "2 items"}
    assert entry.duration_ms >= 0

    with pytest.raises(KeyError):
        traced(Node.GRADE, lambda state: {"made_up": 1})(initial_state("q"))
    with pytest.raises(KeyError):
        traced(Node.GRADE, lambda state: {"trace": []})(initial_state("q"))
