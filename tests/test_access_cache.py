from uuid import uuid4

import pytest

from app.embeddings import HashEmbeddingProvider
from app.retrieval import (
    AccessControlledSearch,
    AccessPolicy,
    Principal,
    SearchHit,
    SemanticAnswerCache,
    stamp_acl,
)
from app.schemas.documents import DocumentChunk, Modality


def _chunk(text):
    return DocumentChunk(document_id=uuid4(), text=text, source="s", modality=Modality.TEXT, ordinal=0)


ALICE = Principal("alice", frozenset({"finance"}))
BOB = Principal("bob", frozenset({"engineering"}))


def test_acl_entries_cover_groups_users_and_public() -> None:
    (salary,) = stamp_acl([_chunk("Salary bands")], ["finance"])
    (note,) = stamp_acl([_chunk("Bob's review")], ["user:bob", "hr"])
    (handbook,) = stamp_acl([_chunk("Holidays")], ["public"])
    policy = AccessPolicy()
    assert policy.allows(salary, ALICE) and not policy.allows(salary, BOB)
    assert policy.allows(note, BOB) and not policy.allows(note, ALICE)
    assert policy.allows(handbook, ALICE) and policy.allows(handbook, BOB)
    legacy = _chunk("old chunk without acl")
    assert AccessPolicy().allows(legacy, BOB) and not AccessPolicy(default_allow=False).allows(legacy, BOB)
    with pytest.raises(ValueError):
        stamp_acl([legacy], [" "])
    with pytest.raises(ValueError):
        Principal(" ")


def test_access_controlled_search_overfetches_then_filters() -> None:
    hits = [SearchHit(c, 1.0) for c in stamp_acl([_chunk("secret")] * 3, ["finance"])]
    hits += [SearchHit(c, 0.5) for c in stamp_acl([_chunk("open")], ["public"])]
    calls = []

    def search(query, k):
        calls.append(k)
        return hits[:k]

    guarded = AccessControlledSearch(search, overfetch=4)
    assert [h.chunk.text for h in guarded("q", 1, BOB)] == ["open"] and calls == [4]
    assert len(guarded("q", 2, ALICE)) == 2


def test_principal_scope_key_is_order_independent() -> None:
    a = Principal("alice", frozenset({"finance", "eu"}))
    b = Principal("alice", frozenset({"eu", "finance"}))
    assert a.scope_key() == b.scope_key() != ALICE.scope_key()


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_cache_hits_same_meaning_within_scope_and_ttl() -> None:
    clock = Clock()
    cache = SemanticAnswerCache(HashEmbeddingProvider(dimension=16), threshold=0.99, ttl_seconds=60, clock=clock)
    cache.store("Who approves refunds?", {"answer": "The finance lead [1]."}, ALICE.scope_key())
    hit = cache.lookup("Who approves refunds?", ALICE.scope_key())
    assert hit is not None and hit.value["answer"] == "The finance lead [1]." and hit.similarity == pytest.approx(1.0)
    assert cache.lookup("Who approves refunds?", BOB.scope_key()) is None
    assert cache.lookup("What is the Qdrant port?", ALICE.scope_key()) is None
    clock.now = 61
    assert cache.lookup("Who approves refunds?", ALICE.scope_key()) is None and len(cache) == 0


class Synonyms:
    """Embeds two phrasings of one question to the same vector."""

    dimension, model_name = 2, "fake"

    def embed_query(self, text):
        return [1.0, 0.0] if "refund" in text.lower() else [0.0, 1.0]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


def test_cache_matches_paraphrases_and_evicts_least_recently_used() -> None:
    cache = SemanticAnswerCache(Synonyms(), max_entries=2)
    cache.store("Who approves refunds?", "A", "s")
    assert cache.lookup("Which person signs off on a refund?", "s").value == "A"
    cache.store("Qdrant port?", "B", "s")
    cache.lookup("refunds", "s")  # touch A so B is the oldest
    cache.store("Third question", "C", "s")
    assert len(cache) == 2 and cache.lookup("refund approver", "s").value == "A"
    with pytest.raises(ValueError):
        SemanticAnswerCache(Synonyms(), threshold=0)
