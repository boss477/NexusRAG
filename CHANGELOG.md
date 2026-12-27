# Changelog

One entry per daily slice. The plan for the remaining days is in
[docs/30-day-plan.md](docs/30-day-plan.md).

## 1.0.0 — 2026-12-28

The first release: all thirty days of the plan. Highlights: corrective, sentence-level RAG on a
LangGraph loop; hybrid dense and BM25 retrieval with RRF and reranking; routes for documents,
tables, images and media, the web, memory and a knowledge graph; Laya and Vega decisions with
abstention; reflection; prompt-injection defence; per-user access control and an answer cache;
memory with deduplication and consolidation; an MCP server; RAGAS-style evaluation with a CI
quality gate and LangSmith tracing; a question API with metrics, rate limits and a Docker image.
See [docs/design.md](docs/design.md).

### Added

- MIT license, community files, a test workflow and a project page published to GitHub Pages.
- Day 30: end-to-end tests, a Dockerfile and Docker CI workflow, configuration docs and the design write-up.

## Days 1 to 12

- Day 1: Foundation ([notes](docs/day-01-foundation.md))
- Day 2: Foundation Hardening ([notes](docs/day-02-foundation-hardening.md))
- Day 3: Canonical Document Contracts ([notes](docs/day-03-document-contracts.md))
- Day 4: Document Loaders ([notes](docs/day-04-document-loaders.md))
- Day 5: Sentence-Aware Chunking ([notes](docs/day-05-chunking.md))
- Day 6: Embedding Provider Interface ([notes](docs/day-06-embeddings.md))
- Day 7: Gemini Embedding 2 ([notes](docs/day-07-gemini-embeddings.md))
- Day 8: Local EmbeddingGemma 2 ([notes](docs/day-08-embeddinggemma.md))
- Day 9: Qdrant indexing and semantic retrieval ([notes](docs/day-09-qdrant.md))
- Day 10: Keyword retrieval ([notes](docs/day-10-keyword.md))
- Day 11: Hybrid retrieval ([notes](docs/day-11-hybrid.md))
- Day 12: Cross-encoder reranking ([notes](docs/day-12-rerank.md))

## Days 13 and on

- Day 13: LangGraph state ([notes](docs/day-13-langgraph-state.md))
- Day 14: Router agent ([notes](docs/day-14-router.md))
- Day 15: Laya decision adapter ([notes](docs/day-15-laya.md))
- Day 16: Vega decision adapter ([notes](docs/day-16-vega.md))
- Day 17: Corrective grading ([notes](docs/day-17-grading.md))
- Day 18: Sentence-level correction ([notes](docs/day-18-sentence-correction.md))
- Day 19: Query rewriting and retry ([notes](docs/day-19-rewrite-retry.md))
- Day 20: Generation and grounding ([notes](docs/day-20-generation-grounding.md))
- Day 21: Reflection loop ([notes](docs/day-21-reflection.md))
- Day 22: OCR, query decomposition and HyDE, parent-child and contextual chunks ([notes](docs/day-22-ocr-query-chunks.md))
- Day 23: Audio and video, semantic answer cache, access control ([notes](docs/day-23-media-cache-access.md))
- Day 24: SQL and tabular retrieval, quality gate in CI, prompt-injection defence ([notes](docs/day-24-sql-quality-injection.md))
- Day 25: Memory storage and recall, visual page search, MCP server ([notes](docs/day-25-memory-visual-mcp.md))
- Day 26: Duplicate detection ([notes](docs/day-26-duplicate-detection.md))
- Day 27: Sleep-phase consolidation ([notes](docs/day-27-consolidation.md))
- Day 28: RAGAS and LangSmith ([notes](docs/day-28-ragas-langsmith.md))
- Day 29: Reliability and operations ([notes](docs/day-29-reliability-operations.md))
- Day 30: Graph retrieval and release ([notes](docs/day-30-graph-retrieval.md))
