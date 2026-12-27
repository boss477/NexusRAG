"""Semantic answer cache: reuse an answer for a question that means the same thing.

Questions are embedded and compared by cosine similarity. A hit needs a similarity at or above
``threshold`` (default 0.92), the same access scope as the stored answer (see ``Principal``), and
an entry younger than ``ttl_seconds``. The cache holds at most ``max_entries`` and drops the least
recently used entry first. Only answered, grounded results should be stored; abstentions are not.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app.embeddings.providers import EmbeddingProvider


@dataclass(frozen=True)
class CacheHit:
    query: str
    value: Any
    similarity: float


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


class SemanticAnswerCache:
    def __init__(
        self,
        embeddings: EmbeddingProvider,
        *,
        threshold: float = 0.92,
        max_entries: int = 1_000,
        ttl_seconds: float = 86_400,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if not 0.0 < threshold <= 1.0 or max_entries < 1 or ttl_seconds <= 0:
            raise ValueError("threshold in (0, 1], positive max_entries and ttl_seconds required")
        self.embeddings = embeddings
        self.threshold = threshold
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self.clock = clock
        self._entries: OrderedDict[int, tuple[str, str, list[float], Any, float]] = OrderedDict()
        self._next = 0

    def __len__(self) -> int:
        return len(self._entries)

    def lookup(self, query: str, scope: str) -> CacheHit | None:
        vector = _normalize(self.embeddings.embed_query(query))
        now = self.clock()
        best: tuple[float, int] | None = None
        for key, (_, entry_scope, entry_vector, _, created) in list(self._entries.items()):
            if now - created > self.ttl_seconds:
                del self._entries[key]
                continue
            if entry_scope != scope:
                continue
            similarity = sum(a * b for a, b in zip(vector, entry_vector, strict=True))
            if similarity >= self.threshold and (best is None or similarity > best[0]):
                best = (similarity, key)
        if best is None:
            return None
        self._entries.move_to_end(best[1])
        stored_query, _, _, value, _ = self._entries[best[1]]
        return CacheHit(stored_query, value, best[0])

    def store(self, query: str, value: Any, scope: str) -> None:
        if not query.strip():
            raise ValueError("query must be non-empty")
        vector = _normalize(self.embeddings.embed_query(query))
        self._entries[self._next] = (query, scope, vector, value, self.clock())
        self._next += 1
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    def clear(self) -> None:
        self._entries.clear()
