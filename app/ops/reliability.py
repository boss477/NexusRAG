"""Timeouts, retries, rate limits and one structured error type.

Every failure the API reports is a :class:`NexusError` with a stable ``code``, an HTTP status,
a message that is safe to show, and whether retrying could help. Provider calls run under
:func:`call_with_timeout` and :func:`retry_call`, and :class:`RateLimiter` keeps one token bucket
per client.
"""

from __future__ import annotations

import concurrent.futures
import random
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

T = TypeVar("T")


@dataclass
class NexusError(Exception):
    code: str
    message: str
    status: int = 500
    retryable: bool = False
    details: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"

    def payload(self, request_id: str | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {"code": self.code, "message": self.message, "retryable": self.retryable}
        if self.details:
            body["details"] = self.details
        if request_id:
            body["request_id"] = request_id
        return {"error": body}


class ProviderTimeoutError(NexusError):
    def __init__(self, what: str, seconds: float) -> None:
        super().__init__("timeout", f"{what} did not finish within {seconds:g} seconds", 504, True,
                         {"timeout_seconds": seconds})


class RateLimitedError(NexusError):
    def __init__(self, retry_after: float) -> None:
        super().__init__("rate_limited", "too many requests; slow down and retry", 429, True,
                         {"retry_after_seconds": round(retry_after, 3)})
        self.retry_after = retry_after


class RetryExhaustedError(NexusError):
    def __init__(self, what: str, attempts: int, last: BaseException) -> None:
        super().__init__("retries_exhausted", f"{what} failed after {attempts} attempts", 503, True,
                         {"attempts": attempts, "last_error": type(last).__name__})
        self.last = last


def to_nexus_error(exc: BaseException) -> NexusError:
    """Map known failures to structured errors. Unknown ones become a generic 500 with no details."""
    if isinstance(exc, NexusError):
        return exc
    from app.agents.decisions import DecisionProviderError
    from app.ingestion.ocr import OCRError

    if isinstance(exc, OCRError):
        return NexusError("ocr_failed", str(exc), 422, False)
    if isinstance(exc, DecisionProviderError):
        return NexusError("provider_unavailable", "a model provider could not answer", 502, True)
    if isinstance(exc, (TimeoutError, concurrent.futures.TimeoutError)):
        return NexusError("timeout", "the request timed out", 504, True)
    if isinstance(exc, (ValueError, FileNotFoundError)):
        return NexusError("invalid_request", str(exc), 400, False)
    return NexusError("internal_error", "something went wrong on our side", 500, False)


_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=16, thread_name_prefix="nexusrag-timeout")


def call_with_timeout(fn: Callable[..., T], seconds: float, *args: Any, what: str = "the call", **kwargs: Any) -> T:
    """Run ``fn`` and give up after ``seconds``. The worker thread is left to finish on its own."""
    if seconds <= 0:
        raise ValueError("seconds must be positive")
    future = _EXECUTOR.submit(fn, *args, **kwargs)
    try:
        return future.result(timeout=seconds)
    except concurrent.futures.TimeoutError:
        future.cancel()
        raise ProviderTimeoutError(what, seconds) from None


def retry_call(
    fn: Callable[[], T],
    *,
    attempts: int = 3,
    base_delay: float = 0.1,
    max_delay: float = 2.0,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
    sleep: Callable[[float], None] = time.sleep,
    jitter: Callable[[], float] = random.random,
    what: str = "the call",
) -> T:
    """Call ``fn`` until it succeeds, with exponential backoff and jitter between attempts."""
    if attempts < 1:
        raise ValueError("attempts must be at least 1")
    last: BaseException | None = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except retry_on as exc:
            if isinstance(exc, NexusError) and not exc.retryable:
                raise
            last = exc
            if attempt < attempts:
                sleep(min(max_delay, base_delay * 2 ** (attempt - 1)) * (0.5 + jitter() / 2))
    assert last is not None
    raise RetryExhaustedError(what, attempts, last) from last


class TokenBucket:
    """``rate`` tokens a second, holding at most ``burst``. Thread-safe."""

    def __init__(self, rate: float, burst: int, clock: Callable[[], float] = time.monotonic) -> None:
        if rate <= 0 or burst < 1:
            raise ValueError("rate must be positive and burst at least 1")
        self.rate, self.burst, self.clock = rate, burst, clock
        self.tokens, self.updated = float(burst), clock()
        self._lock = threading.Lock()

    def acquire(self) -> tuple[bool, float]:
        """Take one token. Returns whether it was granted and, if not, seconds until one is free."""
        with self._lock:
            now = self.clock()
            self.tokens = min(self.burst, self.tokens + (now - self.updated) * self.rate)
            self.updated = now
            if self.tokens >= 1:
                self.tokens -= 1
                return True, 0.0
            return False, (1 - self.tokens) / self.rate


class RateLimiter:
    """One token bucket per key (a client address or API key), keeping the most recent keys."""

    def __init__(self, per_minute: float, burst: int, *, max_keys: int = 10_000,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.rate, self.burst, self.max_keys, self.clock = per_minute / 60.0, burst, max_keys, clock
        self._buckets: OrderedDict[str, TokenBucket] = OrderedDict()
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        with self._lock:
            bucket = self._buckets.pop(key, None) or TokenBucket(self.rate, self.burst, self.clock)
            self._buckets[key] = bucket
            while len(self._buckets) > self.max_keys:
                self._buckets.popitem(last=False)
        granted, wait = bucket.acquire()
        if not granted:
            raise RateLimitedError(wait)


class ResilientDecisionProvider:
    """Wrap a Laya or Vega provider with a timeout, retries and failure counting.

    Failures surface as ``DecisionProviderError``, which every caller already handles by falling
    back to the rules, so a slow or broken model degrades routing and grading instead of failing
    the request.
    """

    def __init__(self, provider: Any, *, timeout_seconds: float = 5.0, attempts: int = 2,
                 metrics: Any = None, sleep: Callable[[float], None] = time.sleep) -> None:
        self.provider = provider
        self.name = provider.name
        self.timeout_seconds, self.attempts, self.sleep = timeout_seconds, attempts, sleep
        self.metrics = metrics

    def _count(self, kind: str) -> None:
        if self.metrics is not None:
            self.metrics.provider_errors.inc(provider=self.name, kind=kind)

    def decide(self, state: str, questions: Any) -> Any:
        from app.agents.decisions import DecisionProviderError

        def once():
            try:
                return call_with_timeout(self.provider.decide, self.timeout_seconds, state, questions,
                                         what=f"{self.name} decision")
            except ProviderTimeoutError:
                self._count("timeout")
                raise
            except DecisionProviderError:
                self._count("error")
                raise

        try:
            return retry_call(once, attempts=self.attempts, base_delay=0.05, sleep=self.sleep,
                              retry_on=(DecisionProviderError, ProviderTimeoutError), what=f"{self.name} decision")
        except RetryExhaustedError as exc:
            raise DecisionProviderError(str(exc)) from exc
