# Day 27 — Sleep-phase consolidation

Added `app/memory/consolidation.py`, a background pass that tidies each owner's memory outside
the query path, the way sleep consolidates the day.

- **Merge related memories.** Duplicates and close paraphrases of the same kind (word-shingle
  Jaccard of at least 0.5, or embedding cosine of at least 0.9) fold into the most important
  one. It keeps the highest importance, absorbs the others' recall counts, records how many it
  merged, and supersedes them. Nothing is deleted.
- **Summarize old sessions.** Events from one session older than a week (two or more of them)
  become one summary record that supersedes them. The summarizer is any function from texts to
  text, such as an LLM call; the default keeps the first three sentences in order.
- **Update importance and recency.** Each memory's importance moves toward a blend of its current
  importance, its recency (the store's half-life decay) and how often it is recalled, with a
  floor so nothing fades to zero.
- **Detect contradictions without blocking.** Facts and preferences that overlap strongly but
  disagree on a number, or where only one is negated ("standup at 9" against "standup at 10"),
  are both marked with `contradicts=<other id>` so recall and generation can see the conflict.
  Neither is removed.
- `ConsolidationWorker` runs passes for every owner on a timer in a daemon thread. The memory
  store is thread-safe, so live recall keeps working during a pass, and an error in one pass is
  logged in `errors` without stopping the worker.

Tests cover merging, session summaries (and the cases that must not be summarized), reweighting,
contradiction flags and the background worker.

This completes the multimodal and memory phase. Next: Day 28 RAGAS and LangSmith.
