import time
from datetime import UTC, datetime, timedelta

import pytest

from app.memory import (
    ConsolidationWorker,
    Consolidator,
    MemoryKind,
    MemoryRecord,
    MemoryStore,
    extractive_summary,
    owners_of,
)

NOW = datetime(2026, 12, 26, tzinfo=UTC)


def _store():
    return MemoryStore(clock=lambda: NOW)


def test_merges_related_memories_into_the_most_important() -> None:
    store = _store()
    keep = store.add(MemoryRecord("alice", MemoryKind.PREFERENCE, "Prefers APA citations in every report", importance=0.9, access_count=2))
    dup = store.add(MemoryRecord("alice", MemoryKind.PREFERENCE, "Prefers APA citations in every single report", importance=0.4, access_count=3))
    store.add(MemoryRecord("alice", MemoryKind.FACT, "Prefers APA citations in every report"))  # other kind stays
    report = Consolidator(store).run_once("alice")
    assert report.merged == 1
    merged = store.get(keep.memory_id)
    assert merged.access_count == 5 and merged.metadata["merged"] == "1"
    assert store.get(dup.memory_id).superseded_by == keep.memory_id
    assert len(store.list("alice")) == 2


def test_summarizes_old_sessions_but_not_recent_or_single_events() -> None:
    store = _store()
    old = NOW - timedelta(days=10)
    for i, text in enumerate(["Asked about refund limits.", "Learned the finance lead approves large refunds.", "Asked how long refunds take."]):
        store.add(MemoryRecord("alice", MemoryKind.EVENT, text, session="s1", created_at=old + timedelta(minutes=i), importance=0.3 + i / 10))
    store.add(MemoryRecord("alice", MemoryKind.EVENT, "Single old event.", session="s2", created_at=old))
    store.add(MemoryRecord("alice", MemoryKind.EVENT, "Recent event one.", session="s3", created_at=NOW))
    store.add(MemoryRecord("alice", MemoryKind.EVENT, "Recent event two.", session="s3", created_at=NOW))
    report = Consolidator(store).run_once("alice")
    assert report.summarized_sessions == 1
    (summary,) = [r for r in store.list("alice") if r.kind is MemoryKind.SUMMARY]
    assert summary.session == "s1" and summary.metadata["summarizes"] == "3"
    assert summary.text.startswith("Asked about refund limits. Learned the finance lead")
    assert not [r for r in store.list("alice") if r.session == "s1" and r.kind is MemoryKind.EVENT]


def test_custom_summarizer_and_extractive_default() -> None:
    assert extractive_summary(["One. Two.", "Three. Four."], max_sentences=3) == "One. Two. Three."
    store = _store()
    for i in range(2):
        store.add(MemoryRecord("a", MemoryKind.EVENT, f"event {i}", session="x", created_at=NOW - timedelta(days=30)))
    Consolidator(store, summarize=lambda texts: f"{len(texts)} events about x").run_once("a")
    assert [r.text for r in store.list("a")] == ["2 events about x"]


def test_reweighting_rewards_use_and_fades_untouched_memories() -> None:
    store = _store()
    used = store.add(MemoryRecord("a", MemoryKind.FACT, "Uses Qdrant", importance=0.5, access_count=10, last_accessed=NOW))
    stale = store.add(MemoryRecord("a", MemoryKind.FACT, "Old note about printers", importance=0.5, created_at=NOW - timedelta(days=365)))
    Consolidator(store).run_once("a")
    assert store.get(used.memory_id).importance > 0.5 > store.get(stale.memory_id).importance >= 0.05


def test_contradictions_are_flagged_not_deleted() -> None:
    store = _store()
    a = store.add(MemoryRecord("a", MemoryKind.FACT, "The team standup is at 9 every morning"))
    b = store.add(MemoryRecord("a", MemoryKind.FACT, "The team standup is at 10 every morning"))
    report = Consolidator(store).run_once("a")
    assert report.merged == 0 and report.contradictions == [(a.memory_id, b.memory_id)]
    assert {r.memory_id: r.metadata["contradicts"] for r in store.list("a")} == {
        a.memory_id: b.memory_id, b.memory_id: a.memory_id,
    }


def test_worker_runs_in_background_and_survives_errors() -> None:
    store = _store()
    store.add(MemoryRecord("a", MemoryKind.FACT, "Same fact here"))
    store.add(MemoryRecord("a", MemoryKind.FACT, "same fact here!"))
    worker = ConsolidationWorker(Consolidator(store), owners_of(store), interval_seconds=0.05)
    worker.start()
    for _ in range(100):
        if worker.reports:
            break
        time.sleep(0.02)
    hits = store.recall("a", "fact", touch=False)  # live recall works during passes
    worker.stop()
    assert worker.reports and worker.reports[0].merged == 1 and len(hits) >= 1

    class Broken(Consolidator):
        def run_once(self, owner):
            raise RuntimeError("disk full")

    bad = ConsolidationWorker(Broken(store), lambda: ["a"], interval_seconds=0.05)
    bad.start()
    time.sleep(0.15)
    bad.stop()
    assert bad.errors and bad.errors[0] == "a: disk full"
    with pytest.raises(ValueError):
        ConsolidationWorker(Consolidator(store), list, interval_seconds=0)
