# Day 20 — Generation and grounding

Added `app/agents/generation.py`, the step that turns verified evidence into a cited answer.

- Only the `relevant` evidence from grading and sentence correction reaches generation. The
  prompt numbers each passage from `[1]` and tells the model to cite after every sentence, use no
  outside knowledge, never name sources itself, and reply `INSUFFICIENT` when the passages do not
  answer the question. `build_context` keeps the passages within `GENERATION_MAX_CONTEXT_CHARS`.
- Citations are never taken from the model. `ground` maps each `[n]` marker back to the chunk it
  numbered and builds a `Citation` from that chunk's metadata: source, page, timestamps,
  bounding box, modality and, for web pages, the title. `Citation.label()` renders them as
  "handbook.pdf, page 7" or "allhands.mp4, 00:12:30-00:12:45".
- Grounding is strict. A marker that points at no passage is removed and counted, a sentence
  left with no valid marker is dropped and counted, and a reply with no valid citation at all
  becomes an abstention instead of an answer.
- `LLMGenerator` wraps any completion function. `ExtractiveGenerator` is the no-model baseline: it
  answers with the sentences that best match the question, each cited to its passage, so the
  whole graph runs end to end without an API key.
- `make_generate_node` writes `answer` and `citations` into the graph state. `build_generator`
  picks the LLM generator when a completion function is passed and the extractive one otherwise.

Next: Day 21 reflection loop.
