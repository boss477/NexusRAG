from datetime import UTC, datetime, timedelta

import pytest

from app.embeddings import HashEmbeddingProvider
from app.memory import MemoryKind, MemoryRecord, MemoryStore, checksum, make_memory_search
from app.schemas.documents import Modality


class Clock:
    def __init__(self):
        self.now = datetime(2026, 12, 26, tzinfo=UTC)

    def __call__(self):
        return self.now


def _store(**kw):
    return MemoryStore(embeddings=HashEmbeddingProvider(dimension=16), clock=Clock(), **kw)


def test_records_validate_and_normalize() -> None:
    with pytest.raises(ValueError):
        MemoryRecord("alice", MemoryKind.FACT, " ")
    with pytest.raises(ValueError):
        MemoryRecord("alice", MemoryKind.FACT, "x", importance=2)
    assert checksum("Prefers  APA citations!") == checksum("prefers apa citations")


def test_add_get_list_update_delete_round_trip() -> None:
    store = _store()
    record = store.add(MemoryRecord("alice", MemoryKind.PREFERENCE, "Prefers APA citations", importance=0.8,
                                    metadata={"topic": "style"}))
    assert store.get(record.memory_id) == record
    store.add(MemoryRecord("bob", MemoryKind.FACT, "Works on the Qdrant migration"))
    assert [r.text for r in store.list("alice")] == ["Prefers APA citations"]
    store.supersede(record.memory_id, "newer")
    assert store.list("alice") == [] and len(store.list("alice", include_superseded=True)) == 1
    store.delete(record.memory_id)
    assert store.get(record.memory_id) is None


def test_recall_is_owner_scoped_ranked_and_touches_records() -> None:
    store = _store()
    store.add(MemoryRecord("alice", MemoryKind.PREFERENCE, "Prefers APA citation style in reports", importance=0.9))
    store.add(MemoryRecord("alice", MemoryKind.EVENT, "Asked about refund limits last week", importance=0.3))
    store.add(MemoryRecord("bob", MemoryKind.PREFERENCE, "Prefers MLA citation style"))
    hits = store.recall("alice", "which citation style do I prefer?")
    assert hits[0].record.text == "Prefers APA citation style in reports"
    assert all(h.record.owner == "alice" for h in hits)
    touched = store.get(hits[0].record.memory_id)
    assert touched.access_count == 1 and touched.last_accessed == store.clock.now
    events = store.recall("alice", "refund limits", kinds=[MemoryKind.EVENT])
    assert [h.record.kind for h in events] == [MemoryKind.EVENT]


def test_recall_prefers_recent_and_important_memories() -> None:
    store = _store(half_life_days=7)
    old = MemoryRecord("alice", MemoryKind.FACT, "Team uses Qdrant for vectors", importance=0.5,
                       created_at=store.clock.now - timedelta(days=60))
    new = MemoryRecord("alice", MemoryKind.FACT, "Team uses Qdrant for vectors now", importance=0.5)
    store.add(old)
    store.add(new)
    assert store.recall("alice", "Qdrant vectors", touch=False)[0].record.memory_id == new.memory_id


def test_memory_route_returns_memory_chunks_apart_from_documents() -> None:
    store = _store()
    store.add(MemoryRecord("alice", MemoryKind.PREFERENCE, "Prefers APA citations"))
    (hit,) = make_memory_search(store, "alice")("citation preference", 3)
    assert hit.chunk.modality is Modality.MEMORY and hit.chunk.source == "memory:preference"
    assert hit.chunk.metadata["authority"] == "memory"
