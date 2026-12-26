# Day 26 — Duplicate detection

Added `app/memory/dedup.py`, which keeps memories and indexes free of repeats.

- Exact duplicates share a checksum of their normalized text, so case, punctuation and spacing do
  not matter ("Prefers APA citations." equals "prefers apa  citations").
- Near-duplicates are caught two ways: word-shingle Jaccard similarity (three-word shingles,
  default threshold 0.8), which needs no model, and embedding cosine similarity (default 0.95)
  when an embedding provider is configured, which catches paraphrases.
- `add_memory` stores a memory only when its owner has no equivalent memory of the same kind.
  A duplicate is not stored again; instead the kept memory takes the higher of the two
  importances, and the result says which memory it duplicated and how it matched.
- `cleanup_memories` plans the removal of duplicates already stored. It is a dry run by default
  and returns the plan. With `dry_run=False` it applies it, keeping the most important memory of
  each group and marking the others as superseded by it rather than deleting them.
- `ChunkDeduplicator` stops repeated indexing: chunks whose normalized text was already indexed,
  from any document or an earlier ingestion, are skipped, with the ID of the chunk they repeat;
  `near=True` also skips near-duplicates.

Next: Day 27 sleep-phase consolidation.
