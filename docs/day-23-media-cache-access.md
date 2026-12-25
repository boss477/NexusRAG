# Day 23 — Audio and video, semantic answer cache, access control

## Audio and video

`app/ingestion/media.py` brings recordings into the same `DocumentChunk` contract as text.

- `WhisperTranscriber` wraps `openai-whisper` (`WHISPER_MODEL`, default `small`). Its
  timestamped segments are merged by `window_segments` into windows of about a minute, and each
  window becomes a chunk with `start_second` and `end_second`, so a citation reads
  "allhands.mp4, 00:12:30-00:13:30".
- For video, `OpenCVFrameSampler` takes one frame every `every_seconds` (10 by default) and any
  Day 22 OCR engine reads them. Frame chunks carry the frame time, the block type and, when the
  engine reports one, a bounding box. A slide that stays on screen is indexed once, at the first
  frame that shows it. If OCR fails, the transcript is still indexed.
- Audio files become the `audio` modality and videos the `video` modality. Both need the `media`
  extra; tests inject a fake transcriber, sampler and OCR engine.

## Access control

`app/retrieval/access.py` checks every hit against the caller before grading or generation can
see it.

- A chunk's `acl` metadata lists group names, `user:<id>` for one person, or `public`.
  `stamp_acl` writes it at ingestion.
- `Principal` is the caller: a user ID and groups. `AccessPolicy.filter` drops hits the caller
  may not see. Chunks indexed before today carry no ACL; `ACCESS_DEFAULT=allow` keeps them
  visible, and `deny` hides them once everything is stamped.
- `AccessControlledSearch` wraps any search function and over-fetches (three times `k` by
  default) so that filtering still leaves `k` hits when the caller can see enough.

## Semantic answer cache

`app/retrieval/cache.py` reuses an answer for a question that means the same thing.

- Questions are embedded and compared by cosine similarity. A hit needs similarity of at least
  `ANSWER_CACHE_THRESHOLD` (0.92), the same access scope as the stored answer
  (`Principal.scope_key`), and an entry younger than `ANSWER_CACHE_TTL_SECONDS` (one day).
- Scoping by access means one user's answer, built from documents only they can see, is never
  served to someone else.
- The cache keeps `max_entries` and drops the least recently used first. It is off by default
  (`ANSWER_CACHE_ENABLED=false`); only answered, grounded results should be stored.

Next: Day 24 SQL and tabular retrieval, with the RAGAS quality gate in CI and prompt-injection
defence.
