import time
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app import main
from app.agents.decisions import DecisionAnswer, DecisionProviderError
from app.agents.laya import DecisionRouter
from app.graph.langsmith import GraphRun
from app.graph.state import Node, NodeTrace
from app.ingestion.ocr import OCRError, load_with_ocr
from app.ops.metrics import FanoutSink, Metrics, MetricsSink, Registry
from app.ops.reliability import (
    NexusError,
    ProviderTimeoutError,
    RateLimitedError,
    RateLimiter,
    ResilientDecisionProvider,
    RetryExhaustedError,
    TokenBucket,
    call_with_timeout,
    retry_call,
    to_nexus_error,
)
from app.schemas.documents import DocumentChunk, Modality
from app.service import NexusService


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


# --- metrics -----------------------------------------------------------------------------

def test_registry_renders_prometheus_text() -> None:
    m = Metrics(Registry())
    m.requests.inc(route="/ask", method="POST", status="200")
    m.requests.inc(2, route="/ask", method="POST", status="200")
    m.request_seconds.observe(0.03, route="/ask", method="POST")
    text = m.registry.render()
    assert "# TYPE nexusrag_http_requests_total counter" in text
    assert 'nexusrag_http_requests_total{route="/ask",method="POST",status="200"} 3' in text
    assert 'nexusrag_http_request_seconds_bucket{route="/ask",method="POST",le="0.025"} 0' in text
    assert 'nexusrag_http_request_seconds_bucket{route="/ask",method="POST",le="0.05"} 1' in text
    assert 'le="+Inf"} 1' in text and 'nexusrag_http_request_seconds_count{route="/ask",method="POST"} 1' in text
    with pytest.raises(ValueError):
        m.requests.inc(route="/ask")
    with pytest.raises(ValueError):
        m.requests.inc(-1, route="/ask", method="POST", status="200")
    with pytest.raises(ValueError):
        m.registry.counter("nexusrag_http_requests_total", "again")


def test_metrics_sink_counts_runs_and_node_time() -> None:
    m = Metrics(Registry())
    start = datetime.now(UTC)
    run = GraphRun(uuid4(), "t", "q", start, start + timedelta(seconds=0.2),
                   {"status": "abstained", "route": "document"},
                   [NodeTrace(Node.RETRIEVE, 12.0, ("hits",)), NodeTrace(Node.REWRITE, 1.0, ())],
                   metadata={"retries": 2})
    MetricsSink(m).record(run)
    assert m.graph_runs.value(status="abstained", route="document") == 1
    assert m.retries.value() == 2
    assert m.node_seconds.count(node="retrieve") == 1

    class Broken:
        def record(self, run):
            raise RuntimeError("down")

    with pytest.raises(RuntimeError):
        FanoutSink(Broken(), MetricsSink(m)).record(run)
    assert m.graph_runs.value(status="abstained", route="document") == 2  # the second sink still ran


# --- timeouts, retries and rate limits ---------------------------------------------------

def test_call_with_timeout() -> None:
    assert call_with_timeout(lambda x: x + 1, 1.0, 1) == 2
    with pytest.raises(ProviderTimeoutError) as info:
        call_with_timeout(time.sleep, 0.05, 1.0, what="sleeping")
    assert info.value.status == 504 and info.value.retryable


def test_retry_backs_off_then_gives_up() -> None:
    delays, calls = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("blip")
        return "ok"

    assert retry_call(flaky, attempts=3, base_delay=0.1, sleep=delays.append, jitter=lambda: 1.0) == "ok"
    assert delays == [0.1, 0.2]
    with pytest.raises(RetryExhaustedError) as info:
        retry_call(lambda: 1 / 0, attempts=2, sleep=lambda s: None, what="dividing")
    assert info.value.details == {"attempts": 2, "last_error": "ZeroDivisionError"}
    fatal = NexusError("invalid_request", "bad", 400, retryable=False)

    def raise_fatal():
        calls.append(1)
        raise fatal

    before = len(calls)
    with pytest.raises(NexusError):
        retry_call(raise_fatal, attempts=5, sleep=lambda s: None)
    assert len(calls) - before == 1


def test_token_bucket_and_per_client_limits() -> None:
    clock = Clock()
    bucket = TokenBucket(rate=2, burst=2, clock=clock)
    assert bucket.acquire()[0] and bucket.acquire()[0]
    granted, wait = bucket.acquire()
    assert not granted and wait == pytest.approx(0.5)
    clock.now = 0.5
    assert bucket.acquire()[0]
    limiter = RateLimiter(per_minute=60, burst=1, clock=clock, max_keys=2)
    limiter.check("a")
    with pytest.raises(RateLimitedError):
        limiter.check("a")
    limiter.check("b")  # other clients are unaffected
    limiter.check("c")
    limiter.check("a")  # "a" was evicted as least recent, so it starts fresh


def test_structured_error_mapping() -> None:
    assert to_nexus_error(OCRError("GPU missing")).payload("r1") == {
        "error": {"code": "ocr_failed", "message": "GPU missing", "retryable": False, "request_id": "r1"}}
    assert to_nexus_error(DecisionProviderError("x")).status == 502
    assert to_nexus_error(TimeoutError()).code == "timeout"
    assert to_nexus_error(KeyError("secret detail")).payload() == {
        "error": {"code": "internal_error", "message": "something went wrong on our side", "retryable": False}}


# --- failure cases -----------------------------------------------------------------------

class SlowOrBrokenProvider:
    name = "laya"

    def __init__(self, mode: str) -> None:
        self.mode, self.calls = mode, 0

    def decide(self, state, questions):
        self.calls += 1
        if self.mode == "slow":
            time.sleep(0.5)
        if self.mode == "broken":
            raise DecisionProviderError("connection refused")
        return [DecisionAnswer(q.id, "sql", 0.9, {"sql": 0.9}) for q in questions]


@pytest.mark.parametrize("mode,kind", [("slow", "timeout"), ("broken", "error")])
def test_provider_failure_falls_back_to_rules_and_is_counted(mode, kind) -> None:
    m = Metrics(Registry())
    provider = SlowOrBrokenProvider(mode)
    resilient = ResilientDecisionProvider(provider, timeout_seconds=0.05, attempts=2, metrics=m, sleep=lambda s: None)
    decision = DecisionRouter(resilient).route("What does the onboarding policy say about laptops?")
    assert decision.source == "rules" and decision.route.value == "document"
    assert provider.calls == 2
    assert m.provider_errors.value(provider="laya", kind=kind) == 2


def _service(*texts: str, **kwargs) -> NexusService:
    service = NexusService(**kwargs)
    service.index([DocumentChunk(document_id=uuid4(), text=t, source=f"d{i}.md", modality=Modality.TEXT, ordinal=0)
                   for i, t in enumerate(texts)])
    return service


def test_empty_retrieval_abstains_after_spending_the_retry_budget() -> None:
    answer = _service(max_retries=2).ask("Which port does Qdrant use for HTTP?")
    assert answer.status == "abstained" and answer.answer is None and answer.citations == []
    assert answer.path.count("rewrite") == 2  # retry exhaustion: both rewrites spent, then finish
    assert answer.path[-2:] == ["grade", "finish"]


def test_irrelevant_hits_exhaust_retries_without_answering() -> None:
    answer = _service("Parking is free on Fridays. The garage charges five dollars.", max_retries=1).ask(
        "Which port does Qdrant use for gRPC traffic?")
    assert answer.status == "abstained" and answer.path.count("rewrite") <= 1


def test_ocr_failure_raises_a_structured_error(tmp_path) -> None:
    image = tmp_path / "scan.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n")

    class FailingEngine:
        name = "unlimited-ocr"

        def parse(self, images):
            raise OCRError("Unlimited-OCR needs a CUDA GPU")

    with pytest.raises(OCRError) as info:
        load_with_ocr(image, FailingEngine())
    error = to_nexus_error(info.value)
    assert error.code == "ocr_failed" and error.status == 422 and not error.retryable


# --- the HTTP API ------------------------------------------------------------------------

@pytest.fixture
def api(monkeypatch):
    service = _service("Qdrant listens on port 6333 for HTTP and port 6334 for gRPC.")
    main.app.dependency_overrides[main.get_service] = lambda: service
    monkeypatch.setattr(main, "limiter", None)
    yield TestClient(main.app, raise_server_exceptions=False), service
    main.app.dependency_overrides.clear()


def test_ask_and_documents_endpoints(api) -> None:
    client, _ = api
    assert client.post("/api/v1/documents", json={"text": "Parking is free on Fridays.", "source": "p.md"}).status_code == 201
    body = client.post("/api/v1/ask", json={"question": "Which port does Qdrant use for HTTP?"}).json()
    assert body["status"] == "answered" and "6333" in body["answer"] and body["citations"]
    assert client.post("/api/v1/ask", json={"question": "Is parking free on Fridays?"}).json()["status"] == "answered"
    assert client.post("/api/v1/ask", json={"question": "   "}).json()["error"]["code"] == "invalid_request"


def test_slow_answers_time_out_with_a_504(api, monkeypatch) -> None:
    client, service = api
    monkeypatch.setattr(main.settings, "request_timeout_seconds", 0.05)
    monkeypatch.setattr(service, "ask", lambda q: time.sleep(0.5))
    response = client.post("/api/v1/ask", json={"question": "anything"}, headers={"X-Request-ID": "slow-1"})
    assert response.status_code == 504
    assert response.json()["error"] == {"code": "timeout", "message": "answering did not finish within 0.05 seconds",
                                        "retryable": True, "details": {"timeout_seconds": 0.05}, "request_id": "slow-1"}


def test_unexpected_errors_are_structured_and_hide_details(api, monkeypatch) -> None:
    client, service = api

    def boom(question):
        raise KeyError("internal secret")

    monkeypatch.setattr(service, "ask", boom)
    response = client.post("/api/v1/ask", json={"question": "anything"})
    assert response.status_code == 500
    assert "secret" not in response.text and response.json()["error"]["code"] == "internal_error"


def test_rate_limit_returns_429_with_retry_after(api, monkeypatch) -> None:
    client, _ = api
    monkeypatch.setattr(main, "limiter", RateLimiter(per_minute=60, burst=2))
    codes = [client.post("/api/v1/ask", json={"question": "Which port does Qdrant use for HTTP?"}).status_code
             for _ in range(3)]
    assert codes == [200, 200, 429]
    refused = client.post("/api/v1/ask", json={"question": "again"})
    assert refused.headers["Retry-After"] == "1" and refused.json()["error"]["code"] == "rate_limited"
    assert client.get("/health").status_code == 200  # health checks are never limited


def test_metrics_endpoint_exposes_request_and_graph_metrics(api) -> None:
    client, _ = api
    client.post("/api/v1/ask", json={"question": "Which port does Qdrant use for HTTP?"})
    text = client.get("/metrics").text
    assert 'nexusrag_http_requests_total{route="/api/v1/ask",method="POST",status="200"}' in text
    assert "nexusrag_http_request_seconds_bucket" in text and "nexusrag_errors_total" in text
