# Day 13 — LangGraph state

Added the orchestration layer in `app/graph/`.

- `RAGState` is the typed graph state: the original and active query, the route, retrieved and
  relevant hits, the answer, the retry counters and a status of running, answered or abstained.
- `TRANSITIONS` lists every edge the loop may take (route → retrieve → grade → generate or
  rewrite or finish, rewrite → retrieve). `build_graph` compiles the LangGraph `StateGraph`
  from that table, and a test checks that the compiled graph has no edge outside it.
- Retries are bounded. The rewrite step spends one retry from `max_retries` and refuses to run
  past it, so a query that never finds evidence ends as `abstained` instead of looping.
  LangGraph's own `recursion_limit` stays as a second guard.
- Every node runs through `traced`, which records a `NodeTrace` (node, duration, which state
  keys it changed and a short summary of each) and rejects writes to unknown state keys. The
  trace list uses an additive reducer, so a run's trace shows the full path.

The nodes are injected through `GraphNodes`, so tests run the whole loop with fakes. LangGraph
is now a core dependency.

Next: Day 14 router agent.
