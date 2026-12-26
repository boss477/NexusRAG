"""Sleep-phase consolidation: tidy memory in the background, never in the query path.

Like sleep consolidating the day's experiences, a background pass over each owner's memories:

1. merges related memories (duplicates and close paraphrases) into the most important one, which
   absorbs the others' access counts and supersedes them;
2. summarizes old session events into one summary record per session, superseding the events;
3. updates importance from recency and use: memories that keep being recalled gain, untouched
   ones fade, within fixed bounds;
4. detects contradictions between facts and preferences (strong overlap but a different number,
   or only one side negated) and marks both records instead of deleting either.

``ConsolidationWorker`` runs passes on a timer in a daemon thread. The memory store is
thread-safe, so live recall keeps working during a pass.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import timedelta

from app.agents.correction import split_sentences
from app.agents.reflection import LexicalSupport
from app.memory.dedup import DuplicateDetector, group_duplicates
from app.memory.store import MemoryKind, MemoryRecord, MemoryStore


@dataclass
class ConsolidationReport:
    owner: str
    merged: int = 0
    summarized_sessions: int = 0
    reweighted: int = 0
    contradictions: list[tuple[str, str]] = field(default_factory=list)


def extractive_summary(texts: Sequence[str], max_sentences: int = 3) -> str:
    sentences = [s for text in texts for s in split_sentences(text)]
    return " ".join(sentences[:max_sentences])


class Consolidator:
    def __init__(
        self,
        store: MemoryStore,
        *,
        detector: DuplicateDetector | None = None,
        summarize: Callable[[Sequence[str]], str] | None = None,
        summarize_after: timedelta = timedelta(days=7),
        min_events: int = 2,
        floor: float = 0.05,
    ) -> None:
        self.store = store
        self.detector = detector or DuplicateDetector(store.embeddings, jaccard_threshold=0.5, cosine_threshold=0.9)
        self.summarize = summarize or extractive_summary
        self.summarize_after = summarize_after
        self.min_events = min_events
        self.floor = floor
        self.checker = LexicalSupport()

    def run_once(self, owner: str) -> ConsolidationReport:
        report = ConsolidationReport(owner)
        report.merged = self._merge(owner)
        report.summarized_sessions = self._summarize_sessions(owner)
        report.reweighted = self._reweight(owner)
        report.contradictions = self._contradictions(owner)
        return report

    def _merge(self, owner: str) -> int:
        merged = 0
        by_kind: dict[MemoryKind, list[MemoryRecord]] = defaultdict(list)
        for record in self.store.list(owner):
            by_kind[record.kind].append(record)
        for records in by_kind.values():
            index = {r.memory_id: r for r in records}
            groups = group_duplicates([(r.memory_id, r.text) for r in records], self.detector,
                                      priority={r.memory_id: r.importance for r in records})
            for group in groups:
                keep = index[group.keep]
                absorbed = [index[d] for d in group.drop]
                self.store.update(replace(
                    keep,
                    importance=max([keep.importance, *(a.importance for a in absorbed)]),
                    access_count=keep.access_count + sum(a.access_count for a in absorbed),
                    metadata={**keep.metadata, "merged": str(len(absorbed) + int(keep.metadata.get("merged", 0)))},
                ))
                for record in absorbed:
                    self.store.supersede(record.memory_id, keep.memory_id)
                merged += len(absorbed)
        return merged

    def _summarize_sessions(self, owner: str) -> int:
        cutoff = self.store.clock() - self.summarize_after
        sessions: dict[str, list[MemoryRecord]] = defaultdict(list)
        for record in self.store.list(owner):
            if record.kind is MemoryKind.EVENT and record.session and record.created_at < cutoff:
                sessions[record.session].append(record)
        done = 0
        for session, events in sessions.items():
            if len(events) < self.min_events:
                continue
            events.sort(key=lambda r: r.created_at)
            text = self.summarize([e.text for e in events]).strip()
            if not text:
                continue
            summary = self.store.add(MemoryRecord(
                owner, MemoryKind.SUMMARY, text, importance=max(e.importance for e in events),
                source="consolidation", session=session, created_at=events[-1].created_at,
                metadata={"summarizes": str(len(events))},
            ))
            for event in events:
                self.store.supersede(event.memory_id, summary.memory_id)
            done += 1
        return done

    def _reweight(self, owner: str) -> int:
        now, changed = self.store.clock(), 0
        for record in self.store.list(owner):
            recency = self.store._recency(record, now)
            usage = min(1.0, record.access_count / 10)
            target = 0.6 * record.importance + 0.25 * recency + 0.15 * usage
            new = round(max(self.floor, min(1.0, target)), 4)
            if abs(new - record.importance) >= 0.01:
                self.store.update(replace(record, importance=new))
                changed += 1
        return changed

    def _contradictions(self, owner: str) -> list[tuple[str, str]]:
        records = [r for r in self.store.list(owner) if r.kind in (MemoryKind.FACT, MemoryKind.PREFERENCE)]
        found = []
        for i, a in enumerate(records):
            for b in records[i + 1:]:
                score = max(self.checker.contradiction(a.text, b.text) or 0.0,
                            self.checker.contradiction(b.text, a.text) or 0.0)
                if score >= 0.6:
                    found.append((a.memory_id, b.memory_id))
                    for record, other in ((a, b), (b, a)):
                        current = self.store.get(record.memory_id)
                        flagged = {*filter(None, current.metadata.get("contradicts", "").split(",")), other.memory_id}
                        self.store.update(replace(current, metadata={**current.metadata, "contradicts": ",".join(sorted(flagged))}))
        return found


class ConsolidationWorker:
    """Run ``Consolidator.run_once`` for each owner every ``interval_seconds`` in a daemon thread."""

    def __init__(self, consolidator: Consolidator, owners: Callable[[], Sequence[str]], *, interval_seconds: float = 3600) -> None:
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        self.consolidator = consolidator
        self.owners = owners
        self.interval_seconds = interval_seconds
        self.reports: list[ConsolidationReport] = []
        self.errors: list[str] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            for owner in self.owners():
                try:
                    self.reports.append(self.consolidator.run_once(owner))
                except Exception as exc:  # noqa: BLE001 - one bad pass must not kill the worker
                    self.errors.append(f"{owner}: {exc}")
            self._stop.wait(self.interval_seconds)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="nexusrag-consolidation", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)


def owners_of(store: MemoryStore) -> Callable[[], list[str]]:
    def owners() -> list[str]:
        with store.lock:
            return [r[0] for r in store.connection.execute("SELECT DISTINCT owner FROM memories").fetchall()]

    return owners
