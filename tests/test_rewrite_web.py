import io
import json
import urllib.error
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from app.agents import (
    LLMRewriter,
    RuleBasedRewriter,
    build_rewriter,
    build_web_client,
    make_rewrite_node,
)
from app.config import Settings
from app.graph import GraphNodes, Status, build_graph, initial_state
from app.retrieval import (
    SearchHit,
    TavilyClient,
    WebResult,
    WebSearchError,
    make_web_node,
    web_hits,
)
from app.schemas.documents import DocumentChunk, Modality


def test_rule_rewriter_strips_filler_then_broadens() -> None:
    rewriter = RuleBasedRewriter()
    q = "What is the refund approval limit for contractors in Germany?"
    assert rewriter.rewrite(q, q, 1) == "refund approval limit contractors germany"
    assert rewriter.rewrite(q, "x", 2) == "refund approval limit contractors"
    assert rewriter.rewrite(q, "x", 9) == "refund approval"
    with pytest.raises(ValueError):
        rewriter.rewrite(q, q, 0)


def test_llm_rewriter_uses_first_line_and_falls_back() -> None:
    assert LLMRewriter(lambda p: '"refund limit contractors"\nbecause...').rewrite("q", "f", 1) == (
        "refund limit contractors"
    )
    rules = RuleBasedRewriter().rewrite("What is the refund limit?", "x", 1)
    for reply in ("", "x" * 400, "FAILED QUERY"):
        assert LLMRewriter(lambda p, r=reply: r).rewrite("What is the refund limit?", "failed query", 1) == rules

    def down(prompt):
        raise TimeoutError

    assert LLMRewriter(down).rewrite("What is the refund limit?", "x", 1) == rules
    assert isinstance(build_rewriter(Settings(_env_file=None)), RuleBasedRewriter)


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


TAVILY_BODY = {
    "query": "q",
    "results": [
        {"title": "Release notes", "url": "https://example.org/a", "content": "Qdrant 1.14 adds X.", "score": 0.9},
        {"title": "Empty", "url": "https://example.org/b", "content": "", "score": 0.1},
    ],
    "images": [],
    "response_time": 0.4,
}


def test_tavily_client_sends_bearer_request_and_parses_results() -> None:
    seen = {}

    def opener(request, timeout):
        seen.update(url=request.full_url, auth=request.get_header("Authorization"),
                    body=json.loads(request.data), timeout=timeout)
        return FakeResponse(json.dumps(TAVILY_BODY).encode())

    results = TavilyClient("tvly-test", opener=opener, timeout_seconds=3).search("qdrant release", 4)
    assert seen == {
        "url": "https://api.tavily.com/search",
        "auth": "Bearer tvly-test",
        "body": {"query": "qdrant release", "max_results": 4, "search_depth": "basic"},
        "timeout": 3,
    }
    assert results[0] == WebResult("Release notes", "https://example.org/a", "Qdrant 1.14 adds X.", 0.9)


def test_tavily_client_validates_and_wraps_errors() -> None:
    with pytest.raises(ValueError):
        TavilyClient("")
    with pytest.raises(ValueError):
        TavilyClient("k", opener=lambda r, timeout: None).search("q", 50)

    def refuse(request, timeout):
        raise urllib.error.URLError("down")

    with pytest.raises(WebSearchError):
        TavilyClient("k", opener=refuse).search("q")
    with pytest.raises(WebSearchError):
        TavilyClient("k", opener=lambda r, timeout: FakeResponse(b'{"nope": []}')).search("q")


def test_web_hits_are_cited_web_chunks_with_stable_ids() -> None:
    results = [WebResult(**{k: v for k, v in r.items() if k != "score"}, score=r["score"])
               for r in TAVILY_BODY["results"]]
    now = datetime(2026, 12, 24, tzinfo=UTC)
    (hit,) = web_hits(results, now=now)
    assert hit.chunk.modality is Modality.WEB and hit.chunk.source == "https://example.org/a"
    assert hit.chunk.metadata == {"title": "Release notes", "retrieved_at": "2026-12-24T00:00:00+00:00"}
    assert web_hits(results, now=now)[0].chunk.chunk_id == hit.chunk.chunk_id


def test_build_web_client_is_off_by_default_and_needs_a_key() -> None:
    assert build_web_client(Settings(_env_file=None)) is None
    with pytest.raises(ValueError):
        build_web_client(Settings(_env_file=None, web_fallback=True))
    client = build_web_client(Settings(_env_file=None, web_fallback=True, tavily_api_key="tvly-x"))
    assert isinstance(client, TavilyClient)


def _doc_hit(text: str) -> SearchHit:
    chunk = DocumentChunk(document_id=uuid4(), text=text, source="doc", modality=Modality.TEXT, ordinal=0)
    return SearchHit(chunk, 1.0)


class FakeWeb:
    def __init__(self, fail=False):
        self.fail, self.queries = fail, []

    def search(self, query, max_results):
        self.queries.append(query)
        if self.fail:
            raise WebSearchError("429")
        return [WebResult("t", "https://example.org/x", "Answer found on the web.", 0.8)]


def _graph(web):
    return GraphNodes(
        route=lambda s: {"route": "document"},
        retrieve=lambda s: {"hits": [_doc_hit("unrelated")]},
        grade=lambda s: {"relevant": [h for h in s["hits"] if h.chunk.modality is Modality.WEB]},
        rewrite=make_rewrite_node(RuleBasedRewriter()),
        generate=lambda s: {"answer": s["relevant"][0].chunk.text},
        web_search=None if web is None else make_web_node(web),
    )


def test_graph_rewrites_until_budget_then_falls_back_to_web() -> None:
    web = FakeWeb()
    result = build_graph(_graph(web))(initial_state("What is the latest Qdrant release?", max_retries=2))
    path = [entry.node.value for entry in result["trace"]]
    assert path == [
        "route", "retrieve", "grade", "rewrite", "retrieve", "grade", "rewrite", "retrieve", "grade",
        "web_search", "grade", "generate", "finish",
    ]
    assert result["active_query"] == "latest qdrant"
    assert web.queries == ["What is the latest Qdrant release?"]
    assert result["status"] is Status.ANSWERED and result["web_searched"]


def test_graph_abstains_when_web_also_fails_or_is_off() -> None:
    failing = build_graph(_graph(FakeWeb(fail=True)))(initial_state("q?", max_retries=0))
    assert failing["status"] is Status.ABSTAINED and failing["web_searched"]
    off = build_graph(_graph(None))(initial_state("q?", max_retries=1))
    assert off["status"] is Status.ABSTAINED and not off["web_searched"]
