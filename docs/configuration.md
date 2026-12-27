# Configuration and model choices

Every setting is an environment variable (or a line in `.env`), read by `app/config.py`. The
defaults need no model, key or network: BM25 retrieval, rule routing, lexical grading,
extractive answers and the knowledge graph all run offline. Anything that calls a model or a
paid service is off until you turn it on.

## Application

| Variable | Default |
|---|---|
| `APP_NAME` | `NexusRAG` |
| `ENVIRONMENT` | `development` |
| `LOG_LEVEL` | `INFO` |
| `API_PREFIX` | `/api/v1` |

## Storage

| Variable | Default |
|---|---|
| `QDRANT_URL` | `http://localhost:6333` |
| `QDRANT_API_KEY` | unset |
| `REDIS_URL` | `redis://localhost:6379/0` |

## Embeddings

| Variable | Default |
|---|---|
| `EMBEDDING_PROVIDER` | `hash-test` |
| `GEMINI_API_KEY` | unset |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-2` |
| `EMBEDDING_DIMENSION` | `1536` |
| `OPENAI_API_KEY` | unset |

## Routing and decisions (Laya, Vega)

| Variable | Default |
|---|---|
| `DECISION_PROVIDER` | `rules` |
| `DECISION_MIN_CONFIDENCE` | `0.6` |
| `DECISION_MIN_MARGIN` | `0.1` |
| `LAYA_BASE_URL` | unset |
| `LAYA_API_KEY` | unset |
| `LAYA_TIMEOUT_SECONDS` | `2.0` |
| `LAYA_TEMPERATURE` | `1.0` |
| `VEGA_MODEL` | `default` |
| `VEGA_LONG_CONTEXT_CHARS` | `20000` |
| `SWITCH_MAX_FAST_CHARS` | `2000` |

## Grading, retries and generation

| Variable | Default |
|---|---|
| `GRADER` | `lexical` |
| `GRADE_RELEVANT_THRESHOLD` | `0.7` |
| `GRADE_IRRELEVANT_THRESHOLD` | `0.3` |
| `GRAPH_MAX_RETRIES` | `2` |
| `GENERATION_MAX_CONTEXT_CHARS` | `8000` |

## Reflection

| Variable | Default |
|---|---|
| `REFLECTION_ENABLED` | `true` |
| `REFLECTION_CHECKER` | `lexical` |
| `REFLECTION_MIN_CONFIDENCE` | `0.75` |

## Web fallback (Tavily)

| Variable | Default |
|---|---|
| `WEB_FALLBACK` | `false` |
| `TAVILY_API_KEY` | unset |
| `TAVILY_MAX_RESULTS` | `5` |
| `TAVILY_SEARCH_DEPTH` | `basic` |
| `TAVILY_TIMEOUT_SECONDS` | `10.0` |

## Access control and answer cache

| Variable | Default |
|---|---|
| `ACCESS_DEFAULT` | `allow` |
| `ANSWER_CACHE_ENABLED` | `false` |
| `ANSWER_CACHE_THRESHOLD` | `0.92` |
| `ANSWER_CACHE_TTL_SECONDS` | `86400` |

## Media

| Variable | Default |
|---|---|
| `WHISPER_MODEL` | `small` |

## Tracing (LangSmith)

| Variable | Default |
|---|---|
| `LANGCHAIN_TRACING_V2` | `false` |
| `LANGCHAIN_API_KEY` | unset |
| `LANGCHAIN_PROJECT` | `NexusRAG` |

## Operations

| Variable | Default |
|---|---|
| `RATE_LIMIT_PER_MINUTE` | `120` |
| `RATE_LIMIT_BURST` | `30` |
| `REQUEST_TIMEOUT_SECONDS` | `30.0` |
| `METRICS_ENABLED` | `true` |

## Model choices

| Job | Default | Optional upgrade | Extra |
|---|---|---|---|
| Embeddings | `hash-test` (deterministic, for tests) | Gemini Embedding 2, or local EmbeddingGemma 2 | `embeddinggemma` |
| Reranking | none | a sentence-transformers cross-encoder | `reranker` |
| Routing, grading, reflection checks | rules and lexical scores | Laya (`laya-serve`), Vega, or both (`laya+vega`) | `vega` |
| Answers | extractive, cited sentences | any LLM behind the `AnswerGenerator` interface | |
| Scanned pages | text layer only | Unlimited-OCR 2 (needs a CUDA GPU) | `ocr` |
| Audio and video | none | Whisper and OpenCV frames | `media` |
| Visual page search | none | ColPali | `visual` |
| Tables | rule-based text to SQL over CSV | an LLM text-to-SQL; Excel files | `tabular` (Excel) |
| Web fallback | off | Tavily | |
| Knowledge graph | rule-based entity and relation extraction | an LLM extractor behind `extract_triples` | |
| Evaluation judges | lexical proxies | Laya, Vega, an LLM, or RAGAS | `ragas` |
| Tracing | off | LangSmith | `langsmith` |
| MCP server | | the MCP Python SDK | `mcp` |

Why these defaults: a fresh clone must install, test and answer questions with no account, GPU
or download. Each model sits behind a small interface with a fake used in tests, so swapping one
in changes configuration, not code.

