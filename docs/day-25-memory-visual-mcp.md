# Day 25 — Memory storage and recall, visual page search, an MCP server

## Memory storage and recall

`app/memory/store.py` adds HippocampAI-inspired memory, kept apart from documents.

- `MemoryRecord` is one memory of one owner: a fact, preference, event or summary, with an
  importance from 0 to 1, its source and session, when it was created and last recalled, how
  often it was recalled, and whether a newer memory superseded it.
- `MemoryStore` keeps records in their own SQLite tables, never in the document indexes. It is
  thread-safe, so the background consolidation coming on Day 27 can run beside live queries.
- `recall` fuses keyword search (FTS5 with Porter stemming, so "citation" finds "citations") and
  embedding similarity with Reciprocal Rank Fusion, then weighs each hit by importance and by
  recency, which halves every `half_life_days` (30 by default) since the memory was last used.
  Recall is scoped to one owner and can be limited to some kinds. Every recalled memory has its
  access count and time updated.
- `make_memory_search` serves the router's `memory` route. Memories come back as chunks with the
  new `memory` modality, a `memory:<kind>` source and `authority=memory`, so generation and the
  reader can tell a remembered preference from a source document.

## Visual page search

`app/retrieval/visual.py` finds pages from their pixels, ColPali style.

- A late-interaction model embeds each page image as many patch vectors and each query as many
  token vectors. `maxsim` scores a page by adding up, for every query token, its best-matching
  patch.
- `ColPaliEmbedder` loads `vidore/colpali-v1.3` through the optional `colpali-engine` package
  (the `visual` extra, GPU recommended) on first use.
- `VisualPageIndex` holds page vectors, replaces pages that are re-indexed, saves and loads them
  as JSON, and returns page-level hits that cite the source and page, ready to fuse with text
  results. Charts, scanned tables and forms are found without OCR.

## MCP server

`app/mcp_server.py` exposes NexusRAG as tools that Claude Code or any other MCP client can call:
`search` (ranked passages with sources), `ask` (the full corrective graph, returning a cited answer
or an abstention, the route and the path taken) and `index_text` (add a passage).

- It runs on `app/service.py`, a small in-process service that wires the defaults that need no
  model or key (BM25, lexical grading, sentence correction, extractive generation, reflection,
  and the prompt-injection guard on retrieval) and accepts optional routes and a generator.
- Tools are registered on the official `mcp` SDK: `MCPServer` in mcp 2.x, `FastMCP` in 1.x.
  Install the `mcp` extra and run `python -m app.mcp_server` over stdio. To use it from Claude
  Code, add it as a stdio MCP server with that command.

Tests cover recall ranking, owner scoping, recency, the memory route, MaxSim, the visual index,
the MCP tool functions, and tool registration and a tool call through the real SDK (skipped when
the `mcp` extra is not installed).

Next: Day 26 duplicate detection.
