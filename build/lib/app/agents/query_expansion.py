"""Query decomposition and HyDE expansion.

A complex question ("compare X and Y", "what is A and when did B change?") often needs evidence
from several places. The decomposer splits it into sub-questions, each retrieved on its own, and
the results are fused with Reciprocal Rank Fusion. HyDE adds one more query: a short hypothetical
answer written by a model, which tends to sit closer to real answer passages in embedding space
than the question does.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from typing import Protocol

from app.embeddings.providers import EmbeddingProvider
from app.retrieval.hybrid import rrf_fuse
from app.retrieval.semantic import SearchHit

Search = Callable[[str, int], list[SearchHit]]

_COMPARE = re.compile(
    r"^(?:compare|what(?:'s| is| are) the differences? between)\s+(.+?)\s+(?:and|with|vs\.?|versus)\s+(.+?)\??$",
    re.IGNORECASE,
)


class Decomposer(Protocol):
    def decompose(self, query: str) -> list[str]: ...


class RuleBasedDecomposer:
    """Split on question marks and semicolons, " and " between two questions, and comparisons."""

    def __init__(self, max_parts: int = 4) -> None:
        if max_parts < 1:
            raise ValueError("max_parts must be positive")
        self.max_parts = max_parts

    def decompose(self, query: str) -> list[str]:
        query = query.strip()
        if not query:
            raise ValueError("query must be non-empty")
        match = _COMPARE.match(query)
        if match:
            left, right = match.group(1).strip(), match.group(2).strip()
            parts = [f"What is {left}?", f"What is {right}?", query]
        else:
            parts = [p.strip() for p in re.split(r"(?<=\?)\s+|;\s*", query) if p.strip()]
            split = []
            for part in parts:
                pieces = re.split(
                    r"\s+and\s+(?=(?:what|when|where|who|why|how|which|is|are|does|do|can)\b)",
                    part,
                    flags=re.IGNORECASE,
                )
                split += [p.strip().rstrip("?") + "?" for p in pieces if p.strip()]
            parts = split
        unique = list(dict.fromkeys(parts))
        return unique[: self.max_parts] or [query]


class LLMDecomposer:
    """Ask a model for sub-questions, one per line; fall back to the rules on a bad reply."""

    PROMPT = (
        "Split the question into at most {n} self-contained sub-questions that can each be "
        "searched on their own. One per line, no numbering. If it is already simple, repeat it."
        "\n\nQuestion: {query}\n\nSub-questions:"
    )

    def __init__(self, complete: Callable[[str], str], *, max_parts: int = 4) -> None:
        self.complete = complete
        self.max_parts = max_parts
        self.fallback = RuleBasedDecomposer(max_parts)

    def decompose(self, query: str) -> list[str]:
        try:
            reply = self.complete(self.PROMPT.format(n=self.max_parts, query=query))
        except Exception:  # noqa: BLE001 - fall back on any client failure
            return self.fallback.decompose(query)
        lines = [re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip() for line in reply.splitlines()]
        parts = list(dict.fromkeys(line for line in lines if 3 <= len(line) <= 300))
        return parts[: self.max_parts] or self.fallback.decompose(query)


class HyDEExpander:
    """Write a short hypothetical answer to search with (Gao et al., 2022)."""

    PROMPT = (
        "Write a short factual passage, two or three sentences, that would answer the question. "
        "It is used only to search for real passages, so do not hedge.\n\nQuestion: {query}\n\nPassage:"
    )

    def __init__(self, complete: Callable[[str], str], *, max_chars: int = 800) -> None:
        self.complete = complete
        self.max_chars = max_chars

    def expand(self, query: str) -> str | None:
        try:
            passage = (self.complete(self.PROMPT.format(query=query)) or "").strip()
        except Exception:  # noqa: BLE001 - HyDE is optional; skip it on failure
            return None
        return passage[: self.max_chars] or None


def hyde_vector(embeddings: EmbeddingProvider, query: str, passage: str | None) -> list[float]:
    """Average the query embedding with the hypothetical passage's, then renormalize."""
    vector = embeddings.embed_query(query)
    if passage:
        other = embeddings.embed_documents([passage])[0]
        vector = [a + b for a, b in zip(vector, other, strict=True)]
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


class MultiQueryRetriever:
    """Retrieve for each sub-question (and the HyDE passage), then fuse with RRF."""

    def __init__(
        self,
        search: Search,
        decomposer: Decomposer | None = None,
        hyde: HyDEExpander | None = None,
        *,
        per_query: int = 10,
    ) -> None:
        self.search = search
        self.decomposer = decomposer or RuleBasedDecomposer()
        self.hyde = hyde
        self.per_query = per_query

    def queries(self, query: str) -> list[str]:
        queries = self.decomposer.decompose(query)
        if query not in queries:
            queries.append(query)
        if self.hyde is not None:
            passage = self.hyde.expand(query)
            if passage:
                queries.append(passage)
        return queries

    def retrieve(self, query: str, limit: int = 5) -> list[SearchHit]:
        results: Sequence[list[SearchHit]] = [self.search(q, self.per_query) for q in self.queries(query)]
        return rrf_fuse(results, limit=limit)
