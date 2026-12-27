"""Send every graph run to LangSmith as a parent run with one child run per node.

The graph already records a typed :class:`~app.graph.state.NodeTrace` for every node. A
:class:`RunSink` receives the finished run (question, answer, status, route and node traces) and
:class:`LangSmithSink` turns it into LangSmith runs through ``langsmith.Client.create_run``.

Tracing is off unless ``LANGCHAIN_TRACING_V2`` is true and ``LANGCHAIN_API_KEY`` is set, the
``langsmith`` package is an optional extra, and a sink that fails is logged and ignored: a
tracing outage never changes or blocks an answer.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from app.graph.state import Node, NodeTrace, RAGState

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GraphRun:
    run_id: uuid.UUID
    name: str
    question: str
    started_at: datetime
    ended_at: datetime
    outputs: dict[str, Any]
    trace: Sequence[NodeTrace]
    error: str | None = None
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


class RunSink(Protocol):
    def record(self, run: GraphRun) -> None: ...


class MemorySink:
    """Keeps runs in a list. Used in tests and for local debugging."""

    def __init__(self) -> None:
        self.runs: list[GraphRun] = []

    def record(self, run: GraphRun) -> None:
        self.runs.append(run)


RUN_TYPES = {Node.RETRIEVE: "retriever", Node.WEB_SEARCH: "retriever", Node.GENERATE: "llm"}


class LangSmithSink:
    """Write runs to LangSmith. ``client`` is a ``langsmith.Client`` or anything with ``create_run``."""

    def __init__(self, client: Any = None, *, project: str = "NexusRAG") -> None:
        self.project = project
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            try:
                from langsmith import Client
            except ImportError as exc:
                raise RuntimeError("Install the langsmith extra to send traces to LangSmith") from exc
            self._client = Client()
        return self._client

    def record(self, run: GraphRun) -> None:
        self.client.create_run(
            name=run.name, run_type="chain", id=run.run_id, project_name=self.project,
            inputs={"question": run.question}, outputs=run.outputs, error=run.error,
            start_time=run.started_at, end_time=run.ended_at, tags=list(run.tags),
            extra={"metadata": run.metadata},
        )
        cursor = run.started_at
        for step, entry in enumerate(run.trace):
            end = cursor + timedelta(milliseconds=entry.duration_ms)
            self.client.create_run(
                name=entry.node.value, run_type=RUN_TYPES.get(entry.node, "chain"),
                id=uuid.uuid5(run.run_id, f"{step}:{entry.node.value}"), parent_run_id=run.run_id,
                project_name=self.project, inputs={"step": step}, outputs=dict(entry.detail),
                start_time=cursor, end_time=end, extra={"metadata": {"updated": list(entry.updated)}},
            )
            cursor = end


def traced_runs(run: Callable[[RAGState], RAGState], sink: RunSink | None, *,
                name: str = "nexusrag", tags: Sequence[str] = ()) -> Callable[[RAGState], RAGState]:
    """Wrap a compiled graph so each call is sent to ``sink``. With no sink it returns ``run``."""
    if sink is None:
        return run

    def wrapped(state: RAGState) -> RAGState:
        started, clock = datetime.now(UTC), time.perf_counter()
        result: RAGState | None = None
        error: str | None = None
        try:
            result = run(state)
            return result
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            ended = started + timedelta(seconds=time.perf_counter() - clock)
            final = result or state
            record = GraphRun(
                run_id=uuid.uuid4(), name=name, question=str(state.get("query", "")),
                started_at=started, ended_at=ended, error=error, tags=tuple(tags),
                outputs={"answer": final.get("answer"), "status": str(final.get("status", "")),
                         "route": final.get("route")},
                trace=list(final.get("trace", [])),
                metadata={"retries": final.get("retries", 0)},
            )
            try:
                sink.record(record)
            except Exception:  # tracing must never break an answer
                logger.warning("could not record graph run %s", record.run_id, exc_info=True)

    return wrapped


def build_sink(settings: Any) -> RunSink | None:
    """LangSmith when tracing is switched on and a key is set; otherwise no tracing."""
    if getattr(settings, "langchain_tracing_v2", False) and getattr(settings, "langchain_api_key", None):
        return LangSmithSink(project=getattr(settings, "langchain_project", "NexusRAG"))
    return None
