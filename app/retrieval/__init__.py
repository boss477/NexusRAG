"""Retrieval implementations and shared result contracts."""

from app.retrieval.hybrid import rrf_fuse
from app.retrieval.keyword import KeywordIndex
from app.retrieval.rerank import CrossEncoderReranker
from app.retrieval.semantic import QdrantIndex, SearchHit
from app.retrieval.web import TavilyClient, WebResult, WebSearchError, make_web_node, web_hits

__all__ = [
    "CrossEncoderReranker",
    "KeywordIndex",
    "QdrantIndex",
    "SearchHit",
    "TavilyClient",
    "WebResult",
    "WebSearchError",
    "make_web_node",
    "rrf_fuse",
    "web_hits",
]
