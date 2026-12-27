"""Wrap graph nodes so every execution leaves a typed trace entry."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from functools import wraps
from typing import Any

from app.graph.state import STATE_KEYS, Node, NodeTrace, RAGState

NodeFn = Callable[[RAGState], Mapping[str, Any]]


def _summarize(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return f"{len(value)} items"
    text = str(value)
    return text if len(text) <= 80 else text[:77] + "..."


def traced(node: Node, fn: NodeFn) -> Callable[[RAGState], dict[str, Any]]:
    """Run ``fn``, reject unknown state keys and append a :class:`NodeTrace`."""

    @wraps(fn)
    def run(state: RAGState) -> dict[str, Any]:
        started = time.perf_counter()
        updates = dict(fn(state) or {})
        unknown = set(updates) - STATE_KEYS
        if unknown:
            raise KeyError(f"node {node} returned unknown state keys: {sorted(unknown)}")
        if "trace" in updates:
            raise KeyError(f"node {node} must not write the trace directly")
        entry = NodeTrace(
            node=node,
            duration_ms=(time.perf_counter() - started) * 1000,
            updated=tuple(sorted(updates)),
            detail={key: _summarize(value) for key, value in sorted(updates.items())},
        )
        return {**updates, "trace": [entry]}

    return run
