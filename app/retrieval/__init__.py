"""Retrieval implementations and shared result contracts."""

from app.retrieval.access import AccessControlledSearch, AccessPolicy, Principal, stamp_acl
from app.retrieval.cache import CacheHit, SemanticAnswerCache
from app.retrieval.hybrid import rrf_fuse
from app.retrieval.keyword import KeywordIndex
from app.retrieval.rerank import CrossEncoderReranker
from app.retrieval.semantic import QdrantIndex, SearchHit
from app.retrieval.tabular import LLMToSQL, RuleBasedSQL, SQLError, TableStore, make_sql_search
from app.retrieval.visual import ColPaliEmbedder, VisualPageIndex, maxsim
from app.retrieval.web import TavilyClient, WebResult, WebSearchError, make_web_node, web_hits

__all__ = [
    "AccessControlledSearch",
    "AccessPolicy",
    "CacheHit",
    "ColPaliEmbedder",
    "CrossEncoderReranker",
    "KeywordIndex",
    "LLMToSQL",
    "Principal",
    "QdrantIndex",
    "RuleBasedSQL",
    "SQLError",
    "SearchHit",
    "SemanticAnswerCache",
    "TableStore",
    "TavilyClient",
    "VisualPageIndex",
    "WebResult",
    "WebSearchError",
    "make_sql_search",
    "make_web_node",
    "maxsim",
    "rrf_fuse",
    "stamp_acl",
    "web_hits",
]
