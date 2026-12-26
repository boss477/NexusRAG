from uuid import uuid4

import pytest

from app.memory import (
    ChunkDeduplicator,
    DuplicateDetector,
    MemoryKind,
    MemoryRecord,
    MemoryStore,
    add_memory,
    cleanup_memories,
    group_duplicates,
    jaccard,
)
from app.schemas.documents import DocumentChunk, Modality


class Paraphrase:
    """Embeds two phrasings of the same preference to the same vector."""

    dimension, model_name = 2, "fake"

    def embed_query(self, text):
        return [1.0, 0.0] if "apa" in text.lower() else [0.0, 1.0]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


def test_compare_finds_exact_jaccard_and_embedding_duplicates() -> None:
    d = DuplicateDetector(Paraphrase())
    assert d.compare("Prefers APA citations.", "prefers apa  citations").kind == "exact"
    near = d.compare("The refund ledger is audited every quarter by an external firm",
                     "The refund ledger is audited every quarter by an external firm today")
    assert near.kind == "near" and near.method == "jaccard"
    emb = d.compare("Likes APA style", "Wants citations in APA", [1.0, 0.0], [1.0, 0.0])
    assert emb.method == "embedding"
    assert d.compare("Parking is free on Fridays", "Laptops are replaced every three years") is None
    assert jaccard("a b", "") == 0.0
    with pytest.raises(ValueError):
        DuplicateDetector(jaccard_threshold=0)


def test_add_memory_prevents_duplicates_and_keeps_higher_importance() -> None:
    store = MemoryStore(embeddings=Paraphrase())
    detector = DuplicateDetector(Paraphrase())
    first = add_memory(store, MemoryRecord("alice", MemoryKind.PREFERENCE, "Prefers APA citations", importance=0.4), detector)
    again = add_memory(store, MemoryRecord("alice", MemoryKind.PREFERENCE, "prefers APA citations!", importance=0.9), detector)
    para = add_memory(store, MemoryRecord("alice", MemoryKind.PREFERENCE, "Wants APA style references"), detector)
    other = add_memory(store, MemoryRecord("bob", MemoryKind.PREFERENCE, "Prefers APA citations"), detector)
    assert first.added and not again.added and again.duplicate_of == first.record.memory_id
    assert again.match.kind == "exact" and store.get(first.record.memory_id).importance == 0.9
    assert not para.added and para.match.method == "embedding"
    assert other.added  # duplicates are per owner
    assert len(store.list("alice")) == 1


def test_cleanup_is_a_dry_run_unless_applied() -> None:
    store = MemoryStore()
    keep = store.add(MemoryRecord("alice", MemoryKind.FACT, "Team uses Qdrant for vector search", importance=0.9))
    dup = store.add(MemoryRecord("alice", MemoryKind.FACT, "team uses qdrant for vector search.", importance=0.2))
    store.add(MemoryRecord("alice", MemoryKind.FACT, "Parking is free on Fridays"))
    plan = cleanup_memories(store, "alice", DuplicateDetector())
    assert not plan.applied and plan.to_remove == [dup.memory_id] and plan.groups[0].keep == keep.memory_id
    assert len(store.list("alice")) == 3
    applied = cleanup_memories(store, "alice", DuplicateDetector(), dry_run=False)
    assert applied.applied and len(store.list("alice")) == 2
    assert store.get(dup.memory_id).superseded_by == keep.memory_id


def test_group_duplicates_prefers_priority() -> None:
    groups = group_duplicates([("a", "same text here"), ("b", "Same text here!")], DuplicateDetector(), priority={"b": 1.0})
    assert groups[0].keep == "b" and groups[0].drop == ["a"]


def _chunk(text):
    return DocumentChunk(document_id=uuid4(), text=text, source="s", modality=Modality.TEXT, ordinal=0)


def test_chunk_deduplicator_prevents_repeated_indexing() -> None:
    dedup = ChunkDeduplicator()
    first = [_chunk("Refunds above 500 USD need the finance lead."), _chunk("Parking is free on Fridays.")]
    fresh, skipped = dedup.filter(first)
    assert len(fresh) == 2 and skipped == []
    again, skipped = dedup.filter([_chunk("refunds above 500 USD need the finance lead"), _chunk("New text.")])
    assert [c.text for c in again] == ["New text."] and skipped[0][1] == str(first[0].chunk_id)
    near = ChunkDeduplicator(near=True)
    near.filter([_chunk("The ledger is audited every quarter by an external audit firm")])
    fresh, skipped = near.filter([_chunk("The ledger is audited every quarter by an external audit firm, always")])
    assert fresh == [] and len(skipped) == 1
