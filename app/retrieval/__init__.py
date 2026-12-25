"""Retrieval implementations and shared result contracts."""

from app.retrieval.access import AccessControlledSearch, AccessPolicy, Principal, stamp_acl
from app.retrieval.cache import CacheHit, SemanticAnswerCache
from app.retrieval.hybrid import rrf_fuse
from app.retrieval.keyword import KeywordIndex
from app.retrieval.rerank import CrossEncoderReranker
from app.retrieval.semantic import QdrantIndex, SearchHit
from app.retrieval.web import TavilyClient, WebResult, WebSearchError, make_web_node, web_hits

__all__ = [
    "AccessControlledSearch",
    "AccessPolicy",
    "CacheHit",
    "CrossEncoderReranker",
    "KeywordIndex",
    "Principal",
    "QdrantIndex",
    "SearchHit",
    "SemanticAnswerCache",
    "TavilyClient",
    "WebResult",
    "WebSearchError",
    "make_web_node",
    "rrf_fuse",
    "stamp_acl",
    "web_hits",
]
