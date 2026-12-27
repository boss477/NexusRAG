"""Operations: Prometheus metrics, timeouts, retries, rate limits and structured errors."""

from app.ops.metrics import REGISTRY, Counter, Gauge, Histogram, MetricsSink, Registry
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

__all__ = [
    "REGISTRY",
    "Counter",
    "Gauge",
    "Histogram",
    "MetricsSink",
    "NexusError",
    "ProviderTimeoutError",
    "RateLimitedError",
    "RateLimiter",
    "Registry",
    "ResilientDecisionProvider",
    "RetryExhaustedError",
    "TokenBucket",
    "call_with_timeout",
    "retry_call",
    "to_nexus_error",
]
