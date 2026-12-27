"""Memory records and recall, kept apart from authoritative documents.

Inspired by HippocampAI's split of what an agent remembers into facts, preferences, events and
summaries. Each record belongs to one owner, carries an importance from 0 to 1, and tracks when
it was created, last recalled and how often. Recall blends keyword search (SQLite FTS5 / BM25)
with embedding similarity through Reciprocal Rank Fusion, then weighs importance and recency.

Memories live in their own SQLite tables, never in the document indexes. When recalled for the
graph's memory route they become chunks with the ``memory`` modality and ``authority=memory``
metadata, so grading, generation and the reader can tell a remembered preference from a source
document.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from uuid import UUID, uuid4

from app.embeddings.providers import EmbeddingProvider
from app.retrieval.semantic import SearchHit
from app.schemas.documents import DocumentChunk, Modality


class MemoryKind(StrEnum):
    FACT = "fact"
    PREFERENCE = "preference"
    EVENT = "event"
    SUMMARY = "summary"


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


def checksum(text: str) -> str:
    return hashlib.sha256(normalize(text).encode()).hexdigest()


@dataclass(frozen=True)
class MemoryRecord:
    owner: str
    kind: MemoryKind
    text: str
    importance: float = 0.5
    source: str = "agent"
    session: str | None = None
    memory_id: str = field(default_factory=lambda: str(uuid4()))
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    last_accessed: datetime | None = None
    access_count: int = 0
    superseded_by: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.owner.strip() or not self.text.strip():
            raise ValueError("owner and text must be non-empty")
        if not 0.0 <= self.importance <= 1.0:
            raise ValueError("importance must be between 0 and 1")

    @property
    def checksum(self) -> str:
        return checksum(self.text)


@dataclass(frozen=True)
class MemoryHit:
    record: MemoryRecord
    score: float


_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
  memory_id TEXT PRIMARY KEY, owner TEXT NOT NULL, kind TEXT NOT NULL, text TEXT NOT NULL,
  importance REAL NOT NULL, source TEXT NOT NULL, session TEXT, created_at TEXT NOT NULL,
  last_accessed TEXT, access_count INTEGER NOT NULL DEFAULT 0, superseded_by TEXT,
  metadata TEXT NOT NULL, checksum TEXT NOT NULL, embedding TEXT
);
CREATE INDEX IF NOT EXISTS memories_owner ON memories(owner, superseded_by);
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(memory_id UNINDEXED, text, tokenize='porter');
"""


def _ts(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


class MemoryStore:
    """Thread-safe SQLite memory store with hybrid recall."""

    def __init__(
        self,
        connection: sqlite3.Connection | None = None,
        embeddings: EmbeddingProvider | None = None,
        *,
        half_life_days: float = 30.0,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.connection = connection or sqlite3.connect(":memory:", check_same_thread=False)
        self.embeddings = embeddings
        self.half_life_days = half_life_days
        self.clock = clock
        self.lock = threading.RLock()
        with self.lock, self.connection:
            self.connection.executescript(_SCHEMA)

    # -- writes -----------------------------------------------------------------------------
    def add(self, record: MemoryRecord) -> MemoryRecord:
        vector = self.embeddings.embed_documents([record.text])[0] if self.embeddings else None
        with self.lock, self.connection:
            self.connection.execute(
                "INSERT INTO memories VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (record.memory_id, record.owner, record.kind.value, record.text, record.importance,
                 record.source, record.session, _ts(record.created_at), _ts(record.last_accessed),
                 record.access_count, record.superseded_by, json.dumps(record.metadata),
                 record.checksum, json.dumps(vector) if vector else None),
            )
            self.connection.execute(
                "INSERT INTO memories_fts (memory_id, text) VALUES (?, ?)", (record.memory_id, record.text)
            )
        return record

    def update(self, record: MemoryRecord) -> MemoryRecord:
        with self.lock, self.connection:
            old = self.get(record.memory_id)
            if old is None or old.owner != record.owner:
                raise ValueError("Unknown memory for this owner")
            if old.text != record.text:
                vector = self.embeddings.embed_documents([record.text])[0] if self.embeddings else None
                self.connection.execute("UPDATE memories SET embedding=? WHERE memory_id=?",
                                        (json.dumps(vector) if vector else None,record.memory_id))
            self.connection.execute(
                "UPDATE memories SET text=?, importance=?, last_accessed=?, access_count=?, "
                "superseded_by=?, metadata=?, checksum=? WHERE memory_id=?",
                (record.text, record.importance, _ts(record.last_accessed), record.access_count,
                 record.superseded_by, json.dumps(record.metadata), record.checksum, record.memory_id),
            )
            self.connection.execute("UPDATE memories_fts SET text=? WHERE memory_id=?", (record.text, record.memory_id))
        return record

    def delete(self, memory_id: str) -> None:
        with self.lock, self.connection:
            self.connection.execute("DELETE FROM memories WHERE memory_id=?", (memory_id,))
            self.connection.execute("DELETE FROM memories_fts WHERE memory_id=?", (memory_id,))

    def supersede(self, old_id: str, new_id: str) -> None:
        with self.lock, self.connection:
            self.connection.execute("UPDATE memories SET superseded_by=? WHERE memory_id=?", (new_id, old_id))

    # -- reads ------------------------------------------------------------------------------
    def _row(self, row: tuple) -> MemoryRecord:
        (memory_id, owner, kind, text, importance, source, session, created, accessed, count,
         superseded, metadata, _checksum, _embedding) = row
        return MemoryRecord(
            owner=owner, kind=MemoryKind(kind), text=text, importance=importance, source=source,
            session=session, memory_id=memory_id, created_at=datetime.fromisoformat(created),
            last_accessed=datetime.fromisoformat(accessed) if accessed else None, access_count=count,
            superseded_by=superseded, metadata=json.loads(metadata),
        )

    def get(self, memory_id: str) -> MemoryRecord | None:
        with self.lock:
            row = self.connection.execute("SELECT * FROM memories WHERE memory_id=?", (memory_id,)).fetchone()
        return self._row(row) if row else None

    def list(self, owner: str, *, include_superseded: bool = False) -> list[MemoryRecord]:
        sql = "SELECT * FROM memories WHERE owner=?" + ("" if include_superseded else " AND superseded_by IS NULL")
        with self.lock:
            rows = self.connection.execute(sql + " ORDER BY created_at", (owner,)).fetchall()
        return [self._row(r) for r in rows]

    def vector(self, memory_id: str) -> list[float] | None:
        with self.lock:
            row = self.connection.execute("SELECT embedding FROM memories WHERE memory_id=?", (memory_id,)).fetchone()
        return json.loads(row[0]) if row and row[0] else None

    def find_by_checksum(self, owner: str, digest: str) -> MemoryRecord | None:
        with self.lock:
            row = self.connection.execute(
                "SELECT * FROM memories WHERE owner=? AND checksum=? AND superseded_by IS NULL", (owner, digest)
            ).fetchone()
        return self._row(row) if row else None

    def _recency(self, record: MemoryRecord, now: datetime) -> float:
        reference = record.last_accessed or record.created_at
        age_days = max(0.0, (now - reference).total_seconds() / 86_400)
        return 0.5 ** (age_days / self.half_life_days)

    def recall(
        self, owner: str, query: str, *, k: int = 5, kinds: Sequence[MemoryKind] | None = None,
        touch: bool = True,
    ) -> list[MemoryHit]:
        if not query.strip() or k < 1:
            raise ValueError("query must be non-empty and k positive")
        candidates = {r.memory_id: r for r in self.list(owner) if not kinds or r.kind in kinds}
        if not candidates:
            return []
        ranks: list[list[str]] = []
        terms = re.findall(r"\w+", query)
        if terms:
            with self.lock:
                rows = self.connection.execute(
                    "SELECT m.memory_id FROM memories_fts JOIN memories m ON m.memory_id=memories_fts.memory_id "
                    "WHERE memories_fts MATCH ? AND m.owner=? AND m.superseded_by IS NULL "
                    + ("AND m.kind IN (" + ",".join("?" for _ in kinds) + ") " if kinds else "")
                    + "ORDER BY bm25(memories_fts) LIMIT 50",
                    (" OR ".join(f'"{t}"' for t in terms), owner, *(kind.value for kind in kinds or [])),
                ).fetchall()
            ranks.append([r[0] for r in rows if r[0] in candidates])
        if self.embeddings:
            q = self.embeddings.embed_query(query)
            scored = []
            for memory_id in candidates:
                v = self.vector(memory_id)
                if v:
                    dot = sum(a * b for a, b in zip(q, v, strict=True))
                    norm = math.sqrt(sum(a * a for a in q)) * math.sqrt(sum(b * b for b in v)) or 1.0
                    scored.append((dot / norm, memory_id))
            ranks.append([m for s, m in sorted(scored, reverse=True) if s > 0.2])
        fused: dict[str, float] = {}
        for ranking in ranks:
            for rank, memory_id in enumerate(ranking, start=1):
                fused[memory_id] = fused.get(memory_id, 0.0) + 1 / (60 + rank)
        now = self.clock()
        hits = [
            MemoryHit(candidates[m], s * (0.5 + candidates[m].importance) * (0.5 + 0.5 * self._recency(candidates[m], now)))
            for m, s in fused.items()
        ]
        hits.sort(key=lambda h: h.score, reverse=True)
        hits = hits[:k]
        if touch:
            with self.lock, self.connection:
                self.connection.executemany(
                    "UPDATE memories SET last_accessed=?, access_count=access_count+1 "
                    "WHERE memory_id=? AND owner=? AND superseded_by IS NULL",
                    [(_ts(now), hit.record.memory_id, owner) for hit in hits],
                )
        return hits


def memory_chunk(hit: MemoryHit) -> SearchHit:
    record = hit.record
    chunk = DocumentChunk(
        chunk_id=UUID(record.memory_id),
        document_id=UUID(record.memory_id),
        text=record.text,
        source=f"memory:{record.kind.value}",
        modality=Modality.MEMORY,
        ordinal=0,
        metadata={"authority": "memory", "kind": record.kind.value, "owner": record.owner,
                  "created_at": record.created_at.isoformat(),
                  "origin":record.source, "memory_id":record.memory_id,
                  "title":f"Memory ({record.kind.value}) - {record.source} - {record.created_at.date()}"},
    )
    return SearchHit(chunk, hit.score)


def make_memory_search(store: MemoryStore, owner: str):
    """A search function for the graph's ``memory`` route."""

    def search(query: str, k: int = 5) -> list[SearchHit]:
        return [memory_chunk(h) for h in store.recall(owner, query, k=k)]

    return search
