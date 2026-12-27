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
  <a href="docs/30-day-plan.md"><img alt="days built: 30 of 30" src="https://img.shields.io/badge/days%20built-30%20of%2030-e03a2f"></a>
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
| **Decisions** | Optional Laya and Vega adapters for typed decisions, with abstention, a fallback to the rules and a comparison harness | Days 15 and 16 |
| **Corrective grading** | Grades each chunk relevant, ambiguous or irrelevant with Laya or Vega, an LLM fallback and a lexical baseline | Day 17 |
| **Sentence correction** | Cuts ambiguous chunks down to their supported sentences, keeping citations, with a full-chunk fallback | Day 18 |
| **Rewrite and retry** | Rewrites failed queries within a retry budget, then falls back to Tavily web search | Day 19 |
| **Generation** | Answers only from verified passages, with citations built from chunk metadata, never from the model | Day 20 |
| **Reflection** | Checks every sentence against its citations, re-retrieves on contradictions and abstains when support stays low | Day 21 |
| **OCR and smarter queries** | OCR for scanned pages with Unlimited-OCR (optional GPU), sub-questions and HyDE, parent-child and contextual chunks | Day 22 |
| **Media, cache and access** | Whisper transcripts and video frame OCR with timestamps, per-user access control, and a semantic answer cache scoped by access | Day 23 |
| **Tables, quality gate, injection defence** | Read-only SQL over CSV and XLSX for aggregations, a quality check in CI, and flagging of passages that try to steer the model | Day 24 |
| **Memory, visual search, MCP** | Owner-scoped memory with hybrid recall, ColPali-style page search, and an MCP server with search and ask tools | Day 25 |
| **Duplicate detection** | Exact and near-duplicate checks that stop repeated memories and repeated indexing, with a dry-run cleanup | Day 26 |
| **Consolidation** | A background pass that merges related memories, summarizes old sessions, reweights importance and flags contradictions | Day 27 |
| **Evaluation and tracing** | A 24-question set in six kinds, lexical, Laya, Vega, LLM and RAGAS judges compared on labelled answers, and LangSmith traces for every graph run | Day 28 |
| **Operations** | Question API, Prometheus metrics with a Grafana dashboard, timeouts, retries, rate limits, structured errors and failure tests | Day 29 |
| **Knowledge-graph route** | Entities and relations from every passage in SQLite; join questions follow the shortest path between the entities they name | Day 30 |
| **Release 1.0.0** | End-to-end tests, a Docker image checked in CI, configuration docs and the design write-up | Day 30 |

All thirty days are built. The design write-up with the measured numbers is in
[docs/design.md](docs/design.md), and every setting is in [docs/configuration.md](docs/configuration.md).

## Architecture

```text
question -> route -> retrieve (document | sql | multimodal | web | memory | graph) -> injection guard
         -> grade passages and sentences -> generate a cited answer -> reflect -> answer
                     |                                                  |
                     +--- nothing relevant: rewrite and retry <---------+--- unsupported
                     +--- retries spent: web search, or abstain
```

The design choices and numbers are in [docs/design.md](docs/design.md).

## 30-day roadmap

The detailed plan is in [docs/30-day-plan.md](docs/30-day-plan.md). All 30 days are complete and published, and NexusRAG 1.0.0 is the first release.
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
docker compose up -d qdrant redis
uvicorn app.main:app --reload
```

Or run everything in Docker with `docker compose up -d` (add `--profile ops` for Prometheus on
port 9090 and Grafana on port 3000). Then index a passage and ask:

```bash
curl -X POST localhost:8000/api/v1/documents -H 'Content-Type: application/json' \
  -d '{"text": "Qdrant listens on port 6333 for HTTP.", "source": "qdrant.md"}'
curl -X POST localhost:8000/api/v1/ask -H 'Content-Type: application/json' \
  -d '{"question": "Which port does Qdrant use for HTTP?"}'
```

Open http://localhost:8000/docs. Semantic search needs a running Qdrant, which
`docker compose up -d` starts. For real cross-encoder reranking, also install the
`reranker` extra: `pip install -e ".[reranker]"`.

## Current status

All 30 days are complete: ingestion, embeddings, semantic and keyword retrieval, RRF fusion, reranking, the LangGraph state, the router and the optional Laya and Vega decision adapters corrective grading, sentence-level correction, query rewriting with a web fallback, grounded generation, reflection, OCR, query decomposition and HyDE, parent-child chunks, audio and video, access control, the answer cache, SQL over tables, the CI quality gate, prompt-injection defence, memory, visual page search, an MCP server, duplicate detection, memory consolidation, model-judged evaluation, LangSmith tracing, operations with a question API, and a knowledge-graph route. Day 30 and the 1.0.0 release are documented in [docs/day-30-graph-retrieval.md](docs/day-30-graph-retrieval.md), and the design write-up in [docs/design.md](docs/design.md).

Decisions are recorded in [docs/](docs/).

## Tests

```bash
pip install -e ".[dev,qdrant]"
pytest
python -m app.evaluation.quality   # the CI quality gate
```

The reranker tests inject a fake scorer and the Laya and Vega tests fake transports and agents, so tests download no weights and call no service.

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md). NexusRAG is released under the [MIT License](LICENSE).
