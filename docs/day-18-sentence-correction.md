# Day 18 — Sentence-level correction

Added `app/agents/correction.py`, which turns ambiguous chunks into usable evidence.

- `SentenceCorrector` splits an ambiguous chunk into sentences and grades each one with the
  same `CorrectiveGrader` chain as Day 17 (Laya or Vega, then an LLM, then the lexical
  baseline).
- It keeps the supported sentences, plus an ambiguous sentence directly next to a supported
  one, because that neighbour often holds what a pronoun like "it" refers to. Irrelevant
  sentences are removed. A chunk with no supported sentence is dropped.
- The corrected chunk keeps its chunk ID, source and citation (page, timestamps, bounding box),
  so citations still point at the original location. Its metadata records
  `corrected=sentences` and how many sentences survived, for example `kept_sentences=2/4`.
- Safe fallback: the corrector keeps the whole chunk, tagged `corrected=fallback`, when the
  chunk has a single sentence, has more than `max_sentences`, when no grader can score any
  sentence, or when the surviving text would be shorter than `min_keep_chars`. Cutting evidence
  by mistake is worse than passing a little extra text to generation.
- `make_grade_node(grader, corrector)` now refines ambiguous chunks inside the graph: corrected
  and fallback chunks join the relevant evidence, and the ambiguous list is emptied.

Tests cover removal, neighbour keeping, citations, every fallback case and the full graph
path from an ambiguous chunk to an answer.

Next: Day 19 query rewriting and retry.
