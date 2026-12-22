# Day 14 — Router agent

Added `app/agents/router.py`, the first agent in the graph.

- `Route` names the five retrieval paths: document, SQL, web, multimodal and memory.
- `RouteDecision` carries the route, a confidence between 0 and 1, a readable reason and the
  source that decided it.
- `RuleBasedRouter` is the deterministic baseline. Each route has a word-boundary keyword
  pattern (aggregations go to SQL, screenshots and recordings to multimodal, "latest" and
  "today" to web, "last time" and "my preferences" to memory). The route with the most matches
  wins, ties go to the earlier rule, and a query with no keywords goes to documents with a low
  confidence of 0.5 so a model router can overrule it later.
- `make_route_node` turns any router into a graph node that writes `route`,
  `route_confidence` and `route_reason` into the state, so the trace shows why a query went
  where it did.
- `QueryRouter` is the protocol the model routers implement next.

Tests cover each route, the default, word boundaries ("summary" is not "sum") and the node
inside the compiled graph.

Next: Day 15 Laya decision adapter.
