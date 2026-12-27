# Day 30 — Graph retrieval and release

Day 30 adds a knowledge-graph route for questions that join facts across documents, then
releases NexusRAG 1.0.0. The graph route was built on Dec 27 and the release on Dec 28.

## Why a graph route

"Who manages the team that owns the Billing Service?" needs two passages:

- "The Payments team owns the Billing Service."
- "Priya Raman manages the Payments team."

The second shares no useful words with the question beyond "manages" and "team", which every
"X manages the Y team" sentence also has. Keyword and vector search find the first passage and
then guess. The two passages are linked only through the entity they share, Payments.

## How it works

`app/retrieval/knowledge_graph.py`:

- **Indexing.** Each sentence's capitalized names become entities ("Bank of America" stays one
  name; punctuation, months and question words are not names). Neighbouring entities in a
  sentence are linked by the words between them ("owns", "depends on"), and a list such as
  "depends on Qdrant and Redis" gives an edge to each item. Every edge keeps its sentence and
  chunk. Entities, edges and chunks live in SQLite; re-indexing a chunk replaces its edges.
- **Query.** The entities the question names are looked up. With two or more, the evidence is the
  shortest path between them (up to three hops). With one, it is the entity's neighbourhood out
  to two hops, with edges whose relation the question mentions first, so "manages the team that
  owns X" follows "owns" and then "manages" before unrelated neighbours.
- **Results.** The chunks along the path come back as ordinary search hits, in path order, each
  labelled with its `graph_path` (for example `Payments -[owns]- Billing Service`) and hop count.
  Grading, generation and citations work unchanged.
- **Fusion and fallback.** Graph hits are fused with keyword hits by Reciprocal Rank Fusion, so a
  passage both find ranks first, and at most one keyword-only passage is kept beside the path
  (more would compete with it during grading). A question that names no known entity goes to
  keyword search alone.
- **Routing.** The router has a new `graph` route for relational questions ("the team that
  owns", "reports to", "depends on", "connected to", "in charge of"). It is checked last, so ties
  still go to the existing routes. `NexusService` (and so the API and the MCP server) indexes
  every chunk into the graph and sends graph-routed questions there.

## Numbers

On the test corpus (nine passages, four of them "X manages the Y team" sentences that compete
with each other), finding every passage a join needs within the top k, where k is the number of
passages needed:

| Retriever | Recall |
|---|---|
| Keyword (BM25) | 0.56 |
| Knowledge graph | 1.00 |

End to end, "Who manages the team that owns the Billing Service?" is routed to the graph and
answered with "Priya Raman", citing both passages.

## Limits

- Extraction is rule-based so it needs no model. It misses entities written in lower case and
  can mislabel relations inside relative clauses ("Priya, who leads Payments, reports to Omar"
  links Payments to Omar). An LLM extractor can replace `extract_triples` behind the same
  signature.
- A one-word entity must be capitalized in the question to match, so a sentence-initial word
  such as "Parking" is not mistaken for a name when the question says "parking".

## Release

- **End-to-end tests** (`tests/test_end_to_end.py`): one service behind the HTTP API and the MCP
  tools. A document question is answered with its citation, a join question goes through the
  graph and cites both passages, an unanswerable question abstains, an injected passage never
  reaches the answer, text indexed through MCP is answerable through the API, and the metrics
  record the session.
- **Docker.** A `Dockerfile` (Python 3.12 slim, non-root user, health check) and an `api` service in
  `docker-compose.yml` next to Qdrant and Redis; Prometheus now scrapes `api:8000`. A new
  `Docker` workflow builds the image on every push and tag, starts it, waits for `/health`,
  indexes a passage, asks a question through `/api/v1/ask` and reads `/metrics`.
- **Documentation.** [configuration.md](configuration.md) lists every setting with its default and
  the model choices; [design.md](design.md) is the design write-up with the measured numbers and
  known limitations.
- **Version 1.0.0** in `pyproject.toml` and the API, and a 1.0.0 section in the changelog.
