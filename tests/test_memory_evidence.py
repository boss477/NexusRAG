from dataclasses import replace

from app.agents.generation import Citation
from app.memory import MemoryStore, MemoryKind, MemoryRecord, make_memory_search
from app.embeddings import HashEmbeddingProvider


def test_scope_before_limit_and_cite():
    store = MemoryStore()
    for i in range(60):
        store.add(MemoryRecord("other", MemoryKind.FACT, "vault"))
    record = store.add(
        MemoryRecord("me", MemoryKind.FACT, "vault location changed", source="log-3")
    )
    (hit,) = make_memory_search(store, "me")("vault")
    citation = Citation.from_hit(1, hit)
    assert citation.chunk_id == record.memory_id and "log-3" in citation.label()


def test_refresh_embedding_after_edit():
    store = MemoryStore(embeddings=HashEmbeddingProvider(dimension=64))
    before = store.add(MemoryRecord("me", MemoryKind.FACT, "red bicycles"))
    old = store.vector(before.memory_id)
    store.update(replace(before, text="green apples"))
    assert old != store.vector(before.memory_id)
    assert store.recall("me", "green")[0].record.text == "green apples"


def test_evidence_includes_revisions_but_excludes_other_owners():
    from app.memory.evidence import evidence

    store = MemoryStore()
    old = store.add(MemoryRecord("me", MemoryKind.FACT, "prior"))
    new = store.add(MemoryRecord("me", MemoryKind.FACT, "current"))
    store.supersede(old.memory_id, new.memory_id)
    store.add(MemoryRecord("someone", MemoryKind.FACT, "hidden"))
    rows = list(evidence(store.connection, "me"))
    assert {r["text"] for r in rows} == {"prior", "current"}
    assert next(r for r in rows if r["text"] == "prior")["superseded_by"] == new.memory_id
