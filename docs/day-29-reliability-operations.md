# Day 29 — Reliability and operations

Day 29 makes NexusRAG observable and predictable when things go wrong, and opens a question API.

## Question API

- `POST /api/v1/documents` with `{"text", "source"}` indexes a passage.
- `POST /api/v1/ask` with `{"question"}` runs the graph and returns the answer, status
  (answered or abstained), route, citations and the path of nodes it took.

Both run on the in-process `NexusService` (BM25 and the offline graph), so the API works with
no model or key. Configured providers plug in through the same service.

## Metrics and dashboards

`GET /metrics` serves Prometheus's text format from a small built-in registry (no extra
dependency): requests by route, method and status, request latency, in-flight requests,
rate-limited requests, structured errors by code, graph runs by status and route, graph and
per-node latency, retries spent, and provider failures by kind.

Graph metrics come from a `MetricsSink` on the same run sink as Day 28's LangSmith traces, so
the graph itself is unchanged. `FanoutSink` sends each run to both.

`docker compose --profile ops up` starts Prometheus (scraping the API on port 8000) and Grafana
on port 3000 with a provisioned NexusRAG dashboard: traffic, p50 and p95 latency, answered
against abstained, p95 time per node, errors, rate limiting, retries per query, provider
failures and in-flight requests.

## Timeouts, retries, rate limits and errors

`app/ops/reliability.py`:

- **One error shape.** Every failure is a `NexusError` with a stable `code`, an HTTP status, a
  message that is safe to show, `retryable`, and the request ID:
  `{"error": {"code": "timeout", "message": "...", "retryable": true, "request_id": "..."}}`.
  Unexpected exceptions become `internal_error` with no internal detail in the response.
- **Timeouts.** `/ask` gives up after `REQUEST_TIMEOUT_SECONDS` (30 by default) with a 504.
- **Retries.** `retry_call` retries with exponential backoff and jitter and stops at once on an
  error marked not retryable.
- **Model providers.** `ResilientDecisionProvider` puts a timeout and retries around Laya or Vega
  and counts each failure. When it still fails, the router and graders fall back to the rules,
  so a slow model makes routing simpler instead of failing the request.
- **Rate limits.** A token bucket per client (`RATE_LIMIT_PER_MINUTE=120`, `RATE_LIMIT_BURST=30`;
  0 turns it off) returns 429 with `Retry-After`. Health, readiness and metrics are never limited.
- **Caching** was already in place: Day 23's semantic answer cache.

## Failure tests

`tests/test_operations.py` covers:

- a provider that hangs and one that refuses connections: both time out or fail twice, are
  counted, and routing falls back to the rules
- empty retrieval: the graph spends its whole retry budget, then abstains with no answer and no
  citations
- irrelevant passages only: no made-up answer
- OCR failure: an `OCRError` maps to a 422 `ocr_failed` error that is not retryable
- retry exhaustion, backoff timing, and errors that must not be retried
- the API's 504 on a slow answer, a structured 500 that hides internal details, 429 with
  `Retry-After`, and the metrics it exposes

Next: Day 30, the knowledge-graph route and the release.
