"""Duplicate detection for memories and indexed chunks.

Exact duplicates share a checksum of their normalized text (case, punctuation and spacing do
not matter). Near-duplicates are caught two ways: word-shingle Jaccard similarity, which needs
no model, and embedding cosine similarity when an embedding provider is available. The same
detector stops a memory from being stored twice, stops a chunk from being indexed twice, and
plans cleanups of what is already stored. Cleanup is a dry run unless asked otherwise.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from app.embeddings.providers import EmbeddingProvider
from app.memory.store import MemoryRecord, MemoryStore, checksum, normalize
from app.schemas.documents import DocumentChunk


def shingles(text: str, size: int = 3) -> set[tuple[str, ...]]:
    words = normalize(text).split()
    if len(words) < size:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + size]) for i in range(len(words) - size + 1)}


def jaccard(a: str, b: str, size: int = 3) -> float:
    sa, sb = shingles(a, size), shingles(b, size)
    return len(sa & sb) / len(sa | sb) if sa and sb else 0.0


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


@dataclass(frozen=True)
class Match:
    kind: str  # "exact" or "near"
    similarity: float
    method: str  # "checksum", "jaccard" or "embedding"


class DuplicateDetector:
    def __init__(
        self,
        embeddings: EmbeddingProvider | None = None,
        *,
        jaccard_threshold: float = 0.8,
        cosine_threshold: float = 0.95,
    ) -> None:
        for value in (jaccard_threshold, cosine_threshold):
            if not 0.0 < value <= 1.0:
                raise ValueError("thresholds must be in (0, 1]")
        self.embeddings = embeddings
        self.jaccard_threshold = jaccard_threshold
        self.cosine_threshold = cosine_threshold

    def compare(self, a: str, b: str, va: Sequence[float] | None = None, vb: Sequence[float] | None = None) -> Match | None:
        if checksum(a) == checksum(b):
            return Match("exact", 1.0, "checksum")
        j = jaccard(a, b)
        if j >= self.jaccard_threshold:
            return Match("near", round(j, 4), "jaccard")
        if va is not None and vb is not None:
            c = cosine(va, vb)
            if c >= self.cosine_threshold:
                return Match("near", round(c, 4), "embedding")
        return None


@dataclass
class DuplicateGroup:
    keep: str
    drop: list[str] = field(default_factory=list)
    matches: dict[str, Match] = field(default_factory=dict)


def _vectors(detector: DuplicateDetector, texts: Sequence[str]) -> list[list[float]] | list[None]:
    if detector.embeddings is None or not texts:
        return [None] * len(texts)
    return detector.embeddings.embed_documents(list(texts))


def group_duplicates(
    items: Sequence[tuple[str, str]], detector: DuplicateDetector, *, priority: dict[str, float] | None = None
) -> list[DuplicateGroup]:
    """Group (id, text) pairs; the first item of each group (or the highest priority) is kept."""
    order = sorted(range(len(items)), key=lambda i: -(priority or {}).get(items[i][0], 0.0))
    vectors = _vectors(detector, [items[i][1] for i in range(len(items))])
    groups: list[DuplicateGroup] = []
    keepers: list[int] = []
    for i in order:
        item_id, text = items[i]
        for group, k in zip(groups, keepers, strict=True):
            match = detector.compare(items[k][1], text, vectors[k], vectors[i])
            if match:
                group.drop.append(item_id)
                group.matches[item_id] = match
                break
        else:
            groups.append(DuplicateGroup(keep=item_id))
            keepers.append(i)
    return [g for g in groups if g.drop]


@dataclass(frozen=True)
class AddResult:
    record: MemoryRecord
    added: bool
    duplicate_of: str | None = None
    match: Match | None = None


def add_memory(store: MemoryStore, record: MemoryRecord, detector: DuplicateDetector) -> AddResult:
    """Store a memory unless an equivalent one exists; a duplicate raises the kept one's importance."""
    existing = store.find_by_checksum(record.owner, record.checksum)
    match = Match("exact", 1.0, "checksum") if existing else None
    if existing is None:
        vector = detector.embeddings.embed_documents([record.text])[0] if detector.embeddings else None
        for other in store.list(record.owner):
            if other.kind is not record.kind:
                continue
            found = detector.compare(other.text, record.text, store.vector(other.memory_id), vector)
            if found:
                existing, match = other, found
                break
    if existing is None:
        return AddResult(store.add(record), True)
    if record.importance > existing.importance:
        existing = store.update(replace(existing, importance=record.importance))
    return AddResult(existing, False, existing.memory_id, match)


@dataclass
class CleanupPlan:
    groups: list[DuplicateGroup]
    applied: bool

    @property
    def to_remove(self) -> list[str]:
        return [item for g in self.groups for item in g.drop]


def cleanup_memories(store: MemoryStore, owner: str, detector: DuplicateDetector, *, dry_run: bool = True) -> CleanupPlan:
    """Plan (and, with ``dry_run=False``, apply) the removal of duplicate memories.

    The kept memory of each group is the most important one; the others are marked as
    superseded by it rather than deleted, so nothing is lost.
    """
    records = store.list(owner)
    groups = group_duplicates(
        [(r.memory_id, r.text) for r in records], detector, priority={r.memory_id: r.importance for r in records}
    )
    if not dry_run:
        for group in groups:
            for memory_id in group.drop:
                store.supersede(memory_id, group.keep)
    return CleanupPlan(groups, applied=not dry_run)


class ChunkDeduplicator:
    """Skip chunks whose text was already indexed, across documents and re-ingestions."""

    def __init__(self, detector: DuplicateDetector | None = None, *, near: bool = False) -> None:
        self.detector = detector or DuplicateDetector()
        self.near = near
        self.seen: dict[str, str] = {}  # checksum -> chunk_id
        self.texts: list[tuple[str, str]] = []

    def filter(self, chunks: Sequence[DocumentChunk]) -> tuple[list[DocumentChunk], list[tuple[DocumentChunk, str]]]:
        """Return (new chunks, skipped (chunk, id of the chunk it duplicates))."""
        fresh, skipped = [], []
        for chunk in chunks:
            digest = checksum(chunk.text)
            if digest in self.seen:
                skipped.append((chunk, self.seen[digest]))
                continue
            if self.near:
                dup = next((cid for cid, text in self.texts if self.detector.compare(text, chunk.text)), None)
                if dup:
                    skipped.append((chunk, dup))
                    continue
            self.seen[digest] = str(chunk.chunk_id)
            self.texts.append((str(chunk.chunk_id), chunk.text))
            fresh.append(chunk)
        return fresh, skipped
