<h1 align="center">NexusRAG</h1>

<p align="center"><strong>A production-oriented corrective, multimodal RAG system, built one tested slice a day.</strong></p>

<p align="center">
A 30-day build combining LangGraph orchestration, corrective retrieval with sentence filtering,
hybrid dense and sparse search on Qdrant, FastAPI, RAGAS evaluation and LangSmith tracing.
Each day adds one tested vertical slice.
</p>

<p align="center">
  <a href="https://github.com/boss477/NexusRAG/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/boss477/NexusRAG/actions/workflows/tests.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="license: MIT" src="https://img.shields.io/badge/license-MIT-1d3fbf"></a>
  <img alt="python: 3.11+" src="https://img.shields.io/badge/python-3.11%2B-1d3fbf?logo=python&logoColor=white">
  <a href="docs/30-day-plan.md"><img alt="days built: 15 of 30" src="https://img.shields.io/badge/days%20built-15%20of%2030-e03a2f"></a>
  <a href="https://boss477.github.io/NexusRAG/"><img alt="website: boss477.github.io" src="https://img.shields.io/badge/website-boss477.github.io-1d3fbf"></a>
</p>

<p align="center"><a href="https://boss477.github.io/NexusRAG/"><img src="docs/images/landing-page.webp" alt="The NexusRAG project page" width="100%"></a></p>

<sub>The project page, with the pipeline, the thirty days and the quick start.</sub>

## What runs today

| Stage | What it does | Built |
|---|---|---|
| **Foundation** | FastAPI app, typed settings, JSON logging, request IDs, health and readiness endpoints | Days 1 to 3 |
| **Ingestion** | TXT, Markdown, PDF and DOCX loaders with page citations, sentence-aware chunking | Days 4 and 5 |
| **Embeddings** | A provider interface, Gemini Embedding 2 and local EmbeddingGemma 2 | Days 6 to 8 |
| **Semantic search** | Indexing and search on Qdrant | Day 9 |
| **Keyword search** | BM25 on SQLite FTS5 | Day 10 |
| **Fusion** | Reciprocal Rank Fusion over dense and sparse results | Day 11 |
| **Reranking** | A cross-encoder over the fused candidates | Day 12 |
| **Orchestration** | A typed LangGraph state, bounded retries and a trace entry for every node | Day 13 |
| **Routing** | A rule-based router for document, SQL, web, multimodal and memory queries | Day 14 |
| **Decisions** | An optional Laya adapter for typed decisions, with abstention and a fallback to the rules | Day 15 |

Next: the Vega adapter, corrective grading, generation and grounding. The full
plan is in [docs/30-day-plan.md](docs/30-day-plan.md).

## Planned architecture

```text
Query -> Router -> Hybrid Retrieval -> Correction -> Generation
                                      ^              |
                                      |              v
                              Web fallback <- Reflection -> Grounding
```

## 30-day roadmap

The detailed plan is in [docs/30-day-plan.md](docs/30-day-plan.md). Days 1 to 15 are complete and published.
From Day 22 the plan also adds query decomposition and HyDE, parent-child and contextual chunks,
a semantic answer cache, per-user access control, a RAGAS quality gate in CI, prompt-injection
defence, visual page search, an MCP server, knowledge-graph retrieval and a design write-up.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev,qdrant]"
copy .env.example .env       # Windows
# cp .env.example .env       # Linux/macOS
docker compose up -d         # Qdrant and Redis
uvicorn app.main:app --reload
```

Open http://localhost:8000/docs. Semantic search needs a running Qdrant, which
`docker compose up -d` starts. For real cross-encoder reranking, also install the
`reranker` extra: `pip install -e ".[reranker]"`.

## Current status

Days 1 to 15 are complete: ingestion, embeddings, semantic and keyword retrieval, RRF fusion, reranking, the LangGraph state, the router and the optional Laya decision adapter. Day 15 is documented in [docs/day-15-laya.md](docs/day-15-laya.md).

Decisions are recorded in [docs/](docs/).

## Tests

```bash
pip install -e ".[dev,qdrant]"
pytest
```

The reranker tests inject a fake scorer and the Laya tests a fake transport, so tests download no weights and call no service.

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md). NexusRAG is released under the [MIT License](LICENSE).
