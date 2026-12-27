"""A small in-process NexusRAG service: index chunks, search, and answer through the graph.

It wires the defaults that need no model, key or network (SQLite BM25, lexical grading and
sentence correction, extractive generation, reflection) and accepts the optional pieces (dense
search, a generator, memory) when they are configured. The MCP server runs on it.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from app.agents.correction import SentenceCorrector
from app.agents.generation import AnswerGenerator, Citation, ExtractiveGenerator, make_generate_node
from app.agents.grading import CorrectiveGrader, GradeThresholds, LexicalGrader, make_grade_node
from app.agents.injection import PatternDetector, guarded_retrieve
from app.agents.reflection import Reflector, make_reflect_node
from app.agents.rewrite import RuleBasedRewriter, make_rewrite_node
from app.agents.router import RuleBasedRouter, make_route_node, make_routed_retrieve
from app.graph import GraphNodes, build_graph, initial_state
from app.graph.langsmith import RunSink, traced_runs
from app.retrieval.keyword import KeywordIndex
from app.retrieval.knowledge_graph import KnowledgeGraph, make_graph_search
from app.retrieval.semantic import SearchHit
from app.schemas.documents import DocumentChunk

Search = Callable[[str, int], list[SearchHit]]


@dataclass
class Answer:
    question: str
    answer: str | None
    citations: list[Citation]
    status: str
    route: str | None
    path: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "status": self.status,
            "route": self.route,
            "citations": [{"marker": c.marker, "label": c.label(), "source": c.source, "page": c.page,
                           "start_second": c.start_second, "end_second": c.end_second} for c in self.citations],
            "path": self.path,
        }


class NexusService:
    def __init__(
        self,
        *,
        extra_routes: dict[str, Search] | None = None,
        generator: AnswerGenerator | None = None,
        max_retries: int = 1,
        per_query: int = 5,
        sink: RunSink | None = None,
    ) -> None:
        self.keyword = KeywordIndex(sqlite3.connect(":memory:", check_same_thread=False))
        self.per_query = per_query
        self.max_retries = max_retries
        grader = CorrectiveGrader([LexicalGrader()], GradeThresholds(relevant=0.6, irrelevant=0.2))
        self.graph = KnowledgeGraph()
        searches: dict[str, Search] = {
            "document": self.keyword.search,
            "graph": make_graph_search(self.graph, self.keyword.search),
            **(extra_routes or {}),
        }
        nodes = GraphNodes(
            route=make_route_node(RuleBasedRouter()),
            retrieve=guarded_retrieve(make_routed_retrieve(searches, k=per_query), PatternDetector()),
            grade=make_grade_node(grader, SentenceCorrector(grader, min_keep_chars=20)),
            rewrite=make_rewrite_node(RuleBasedRewriter()),
            generate=make_generate_node(generator or ExtractiveGenerator()),
            reflect=make_reflect_node(Reflector()),
        )
        self._run = traced_runs(build_graph(nodes), sink, name="nexusrag.ask")

    def index(self, chunks: Sequence[DocumentChunk]) -> int:
        chunks = list(chunks)
        self.graph.add(chunks)
        return self.keyword.upsert(chunks)

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        return self.keyword.search(query, k)

    def ask(self, question: str) -> Answer:
        state = self._run(initial_state(question, max_retries=self.max_retries))
        return Answer(
            question=question,
            answer=state.get("answer"),
            citations=list(state.get("citations") or []),
            status=str(state["status"]),
            route=state.get("route"),
            path=[entry.node.value for entry in state.get("trace", [])],
        )
