<h1 align="center">NexusRAG</h1>

<p align="center"><strong>Ask questions across documents, tables, and media. Trace each answer back to its sources.</strong></p>

<p align="center">
  <a href="https://github.com/boss477/NexusRAG/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/boss477/NexusRAG?color=2563eb"></a>
  <a href="https://github.com/boss477/NexusRAG/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/boss477/NexusRAG/actions/workflows/tests.yml/badge.svg"></a>
  <a href="https://github.com/boss477/NexusRAG/actions/workflows/docker.yml"><img alt="Docker" src="https://github.com/boss477/NexusRAG/actions/workflows/docker.yml/badge.svg"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-2563eb">
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-2563eb"></a>
</p>

<p align="center">
  <a href="https://boss477.github.io/NexusRAG/">Project site</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/design.md">Design and benchmarks</a> ·
  <a href="docs/configuration.md">Configuration</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

NexusRAG is a retrieval-augmented generation service for Python applications and AI agents.
It combines semantic search in Qdrant with BM25 keyword search, then checks which sentences
support an answer. When evidence is weak, it can rewrite the query, retry retrieval, or
abstain. Applications can use the FastAPI endpoints, and agents can use the MCP server.

## Quick start

With Docker Compose installed, start the API, Qdrant, and Redis.

~~~bash
git clone https://github.com/boss477/NexusRAG.git
cd NexusRAG
docker compose up -d --build
~~~

Once the [health endpoint](http://localhost:8000/health) responds, open the
[interactive API docs](http://localhost:8000/docs) or try this example in Bash.

~~~bash
curl -fsS http://localhost:8000/api/v1/documents -H 'Content-Type: application/json' \
  -d '{"text":"Qdrant listens on port 6333 for HTTP.","source":"qdrant.md"}'

curl -fsS http://localhost:8000/api/v1/ask -H 'Content-Type: application/json' \
  -d '{"question":"Which port does Qdrant use for HTTP?"}'
~~~

The response should have status `answered` and include **6333**. The
[Docker workflow](.github/workflows/docker.yml) checks this example in CI.

## How it works

| Stage | What NexusRAG does |
| --- | --- |
| Ingest | Splits text, Markdown, PDF, and DOCX files into passages. Optional OCR and transcription support scanned pages, audio, and video. |
| Route | Selects document search, read-only SQL, visual retrieval, web search, memory, or a knowledge graph. |
| Retrieve | Combines dense and keyword results using reciprocal rank fusion. An optional cross-encoder reranks candidates. |
| Check evidence | Grades passages, filters ambiguous text at sentence level, and retries weak queries within a configured limit. |
| Answer | Generates a cited response, checks for contradictions, and can abstain when support is insufficient. |

LangGraph coordinates these steps. The [design guide](docs/design.md) covers retrieval
trade-offs and evaluation results. The [configuration reference](docs/configuration.md)
covers embedding providers, access controls, caching, and tracing.

## Local development

Use Python 3.11 or later. Create a virtual environment with `python -m venv .venv` and
activate it with `source .venv/bin/activate` on macOS or Linux, or
`.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Copy `.env.example` to `.env`.

~~~bash
pip install -e ".[dev,qdrant]"
docker compose up -d qdrant redis
uvicorn app.main:app --reload
~~~

Install `pip install -e ".[reranker]"` for cross-encoder reranking.
For monitoring with the Docker deployment, run `docker compose --profile ops up -d`
to start [Prometheus](http://localhost:9090) and [Grafana](http://localhost:3000).

See the [development log](docs/30-day-plan.md) for the original implementation sequence.

## Tests

```bash
pip install -e ".[dev,qdrant]"
pytest
python -m app.evaluation.quality   # the CI quality gate
```

The reranker tests inject a fake scorer and the Laya and Vega tests fake transports and agents, so tests download no weights and call no service.

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md). NexusRAG is released under the [MIT License](LICENSE).
