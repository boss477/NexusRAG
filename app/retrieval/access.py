"""Per-user access control at retrieval time.

A chunk's ``acl`` metadata lists who may see it as comma-separated entries: group names,
``user:<id>`` for one person, or ``public``. ``stamp_acl`` writes it at ingestion. At query time
every hit is checked against the caller's ``Principal`` before grading or generation can see it,
so restricted text never reaches the model or the answer cache of another user.

Chunks indexed before Day 23 carry no ``acl``. ``AccessPolicy(default_allow=True)`` (the default,
``ACCESS_DEFAULT=allow``) keeps them visible; set ``deny`` once everything is stamped.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

from app.retrieval.semantic import SearchHit
from app.schemas.documents import DocumentChunk

Search = Callable[[str, int], list[SearchHit]]


@dataclass(frozen=True)
class Principal:
    user_id: str
    groups: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if not self.user_id.strip():
            raise ValueError("user_id must be non-empty")

    @property
    def entries(self) -> frozenset[str]:
        return frozenset({"public", f"user:{self.user_id}", *self.groups})

    def scope_key(self) -> str:
        """A stable key for caches: two callers share cached answers only with equal access."""
        return "|".join(sorted(self.entries))


def stamp_acl(chunks: Iterable[DocumentChunk], entries: Iterable[str]) -> list[DocumentChunk]:
    acl = ",".join(sorted({e.strip() for e in entries if e.strip()}))
    if not acl:
        raise ValueError("an ACL needs at least one entry")
    return [c.model_copy(update={"metadata": {**c.metadata, "acl": acl}}) for c in chunks]


@dataclass(frozen=True)
class AccessPolicy:
    default_allow: bool = True

    def allows(self, chunk: DocumentChunk, principal: Principal) -> bool:
        raw = chunk.metadata.get("acl")
        if raw is None:
            return self.default_allow
        return bool({e.strip() for e in raw.split(",")} & principal.entries)

    def filter(self, hits: Sequence[SearchHit], principal: Principal) -> list[SearchHit]:
        return [hit for hit in hits if self.allows(hit.chunk, principal)]


class AccessControlledSearch:
    """Wrap a search function; over-fetch so filtering still leaves ``k`` hits when it can."""

    def __init__(self, search: Search, policy: AccessPolicy | None = None, *, overfetch: int = 3) -> None:
        if overfetch < 1:
            raise ValueError("overfetch must be at least 1")
        self.search = search
        self.policy = policy or AccessPolicy()
        self.overfetch = overfetch

    def __call__(self, query: str, k: int, principal: Principal) -> list[SearchHit]:
        return self.policy.filter(self.search(query, k * self.overfetch), principal)[:k]
