# Day 17 — Corrective grading

Added `app/agents/grading.py`, which labels every retrieved chunk as relevant, ambiguous or
irrelevant before anything is generated from it.

- A grader scores how well a passage helps answer the query, from 0 to 1, or returns nothing
  when it will not say. `GradeThresholds` turns a score into a grade: at or above
  `GRADE_RELEVANT_THRESHOLD` (0.7) is relevant, at or below `GRADE_IRRELEVANT_THRESHOLD` (0.3)
  is irrelevant, and anything between is ambiguous.
- `DecisionGrader` asks Laya, Vega or both (whatever `DECISION_PROVIDER` names) a noul question,
  "the passage contains information that helps answer the question", and uses `P(true)` as the
  score. An abstention is respected rather than turned into a guess.
- `LLMGrader` wraps any text completion function as the fallback when a decision model is
  missing or unsure. It accepts only a number between 0 and 1 and treats anything else as a
  failure.
- `LexicalGrader` is the dependency-free baseline: the share of the query's content words that
  appear in the passage.
- `CorrectiveGrader` runs its graders in order and takes the first usable score. Each graded
  chunk keeps the score, the grader that decided and the reason, for example
  `laya failed (timeout); vega abstained; llm scored 0.90`. A chunk nobody can grade is
  ambiguous, never relevant.
- `make_grade_node` writes `relevant` and `ambiguous` into the graph state and drops
  irrelevant chunks. Generation still reads only `relevant`; Day 18 refines the ambiguous ones.

`build_grader(settings, llm=...)` builds the chain: the decision provider when `GRADER=decision`,
then the LLM if one is passed, then the lexical baseline.

Next: Day 18 sentence-level correction.
