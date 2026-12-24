"""Web search fallback through Tavily, used when documents hold no usable evidence.

Off by default. Web results become ``DocumentChunk`` records with the ``web`` modality, the page
URL as the source and the retrieval time in the metadata, so they are graded, cited and kept
apart from authoritative documents like any other chunk.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol
from uuid import NAMESPACE_URL, uuid5

from app.retrieval.semantic import SearchHit
from app.schemas.documents import DocumentChunk, Modality


class WebSearchError(RuntimeError):
    """The web search provider could not be reached or answered badly."""


@dataclass(frozen=True)
class WebResult:
    title: str
    url: str
    content: str
    score: float


class WebSearchClient(Protocol):
    def search(self, query: str, max_results: int) -> list[WebResult]: ...


class TavilyClient:
    """Minimal client for ``POST https://api.tavily.com/search`` using the standard library."""

    url = "https://api.tavily.com/search"

    def __init__(
        self,
        api_key: str,
        *,
        search_depth: str = "basic",
        timeout_seconds: float = 10.0,
        opener: Callable[..., Any] = urllib.request.urlopen,
    ) -> None:
        if not api_key:
            raise ValueError("a Tavily API key is required")
        if search_depth not in {"basic", "advanced", "fast", "ultra-fast"}:
            raise ValueError("unknown search_depth")
        self.api_key = api_key
        self.search_depth = search_depth
        self.timeout_seconds = timeout_seconds
        self._open = opener

    def search(self, query: str, max_results: int = 5) -> list[WebResult]:
        if not query.strip():
            raise ValueError("query must be non-empty")
        if not 1 <= max_results <= 20:
            raise ValueError("max_results must be between 1 and 20")
        body = {"query": query, "max_results": max_results, "search_depth": self.search_depth}
        request = urllib.request.Request(
            self.url,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        try:
            with self._open(request, timeout=self.timeout_seconds) as response:
                payload = json.loads(response.read().decode())
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise WebSearchError(f"Tavily request failed: {exc}") from exc
        try:
            return [
                WebResult(
                    title=str(item.get("title") or ""),
                    url=str(item["url"]),
                    content=str(item.get("content") or ""),
                    score=float(item.get("score") or 0.0),
                )
                for item in payload["results"]
            ]
        except (KeyError, TypeError, ValueError) as exc:
            raise WebSearchError("Tavily response has no usable results") from exc


def web_hits(results: list[WebResult], *, now: datetime | None = None) -> list[SearchHit]:
    """Turn web results into cited chunks; results with no text are skipped."""
    retrieved = (now or datetime.now(UTC)).isoformat()
    hits = []
    for ordinal, result in enumerate(r for r in results if r.content.strip()):
        document_id = uuid5(NAMESPACE_URL, result.url)
        chunk = DocumentChunk(
            chunk_id=uuid5(document_id, result.content),
            document_id=document_id,
            text=result.content.strip(),
            source=result.url,
            modality=Modality.WEB,
            ordinal=ordinal,
            metadata={"title": result.title, "retrieved_at": retrieved},
        )
        hits.append(SearchHit(chunk=chunk, score=result.score))
    return hits


def make_web_node(client: WebSearchClient, *, max_results: int = 5):
    """Graph node: search the web for the original question and hand the hits to grading."""

    def web_node(state: dict[str, Any]) -> dict[str, Any]:
        try:
            hits = web_hits(client.search(state["query"], max_results))
        except WebSearchError:
            hits = []
        return {"hits": hits, "web_searched": True}

    return web_node
