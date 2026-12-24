# Day 21 — Reflection loop

Added `app/agents/reflection.py`, a check of every answer against its own citations before it
is returned.

- Each answer sentence is checked against the passages it cites. Groundedness is the share of
  sentences that at least one cited passage supports. A sentence whose cited passage contradicts
  it is recorded, and confidence is groundedness reduced by the share of contradicted sentences.
- `LexicalSupport` is the baseline checker. Support is word overlap between the sentence and the
  passage. A contradiction is flagged when the two overlap strongly but disagree on a number
  ("port 8080" against "port 6333"), or when only one of them is negated.
- `DecisionSupport` asks Laya or Vega two noul questions in one call, "the passage supports the
  claim" and "the passage contradicts the claim", caches the pair, and treats an abstention or a
  failure as no score.
- `Reflector` returns a verdict: accept when confidence reaches `REFLECTION_MIN_CONFIDENCE`
  (0.75) and nothing is contradicted; otherwise retry while the retry budget lasts, else abstain.
- In the graph, a new `reflect` node runs after `generate`. On retry it withdraws the answer and
  sends the query back through rewrite and retrieval; on abstain it withdraws the answer and its
  citations, so the run ends as `abstained` rather than returning an unsupported answer. Turning
  reflection off (`REFLECTION_ENABLED=false`) compiles the graph without the node.

This completes the agentic and corrective loop: route, retrieve, grade, correct sentences,
rewrite or search the web, generate with citations, and reflect.

Next: Day 22 OCR and visual documents, with query decomposition, HyDE, and parent-child and
contextual chunks.
