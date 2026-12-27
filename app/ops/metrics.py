"""Prometheus metrics in the text exposition format, with no extra dependency.

A small registry of counters, gauges and histograms with labels, rendered for ``GET /metrics``.
:class:`MetricsSink` plugs into the graph's run sink (Day 28), so every answered or abstained
query and every node's duration is counted without touching the graph itself.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Iterable, Sequence

from app.graph.langsmith import GraphRun

DEFAULT_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)
LabelValues = tuple[str, ...]


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _labels(names: Sequence[str], values: Sequence[str], extra: str = "") -> str:
    parts = [f'{n}="{_escape(v)}"' for n, v in zip(names, values, strict=True)]
    if extra:
        parts.append(extra)
    return "{" + ",".join(parts) + "}" if parts else ""


def _number(value: float) -> str:
    if math.isinf(value):
        return "+Inf" if value > 0 else "-Inf"
    return repr(float(value)) if not float(value).is_integer() else str(int(value))


class _Metric:
    kind = "untyped"

    def __init__(self, name: str, help_text: str, labels: Sequence[str] = ()) -> None:
        self.name, self.help, self.label_names = name, help_text, tuple(labels)
        self._lock = threading.Lock()

    def _key(self, labels: dict[str, str]) -> LabelValues:
        if set(labels) != set(self.label_names):
            raise ValueError(f"{self.name} takes labels {self.label_names}, got {sorted(labels)}")
        return tuple(str(labels[n]) for n in self.label_names)

    def header(self) -> list[str]:
        return [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} {self.kind}"]


class Counter(_Metric):
    kind = "counter"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._values: dict[LabelValues, float] = {}

    def inc(self, amount: float = 1.0, **labels: str) -> None:
        if amount < 0:
            raise ValueError("counters only go up")
        key = self._key(labels)
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + amount

    def value(self, **labels: str) -> float:
        return self._values.get(self._key(labels), 0.0)

    def render(self) -> Iterable[str]:
        yield from self.header()
        for key, value in sorted(self._values.items()):
            yield f"{self.name}{_labels(self.label_names, key)} {_number(value)}"


class Gauge(Counter):
    kind = "gauge"

    def set(self, value: float, **labels: str) -> None:
        with self._lock:
            self._values[self._key(labels)] = value

    def inc(self, amount: float = 1.0, **labels: str) -> None:
        key = self._key(labels)
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + amount

    def dec(self, amount: float = 1.0, **labels: str) -> None:
        self.inc(-amount, **labels)


class Histogram(_Metric):
    kind = "histogram"

    def __init__(self, name: str, help_text: str, labels: Sequence[str] = (),
                 buckets: Sequence[float] = DEFAULT_BUCKETS) -> None:
        super().__init__(name, help_text, labels)
        if list(buckets) != sorted(buckets) or not buckets:
            raise ValueError("buckets must be sorted and non-empty")
        self.buckets = (*tuple(buckets), math.inf)
        self._counts: dict[LabelValues, list[int]] = {}
        self._sums: dict[LabelValues, float] = {}

    def observe(self, value: float, **labels: str) -> None:
        key = self._key(labels)
        with self._lock:
            counts = self._counts.setdefault(key, [0] * len(self.buckets))
            for i, bound in enumerate(self.buckets):
                if value <= bound:
                    counts[i] += 1
            self._sums[key] = self._sums.get(key, 0.0) + value

    def count(self, **labels: str) -> int:
        counts = self._counts.get(self._key(labels))
        return counts[-1] if counts else 0

    def render(self) -> Iterable[str]:
        yield from self.header()
        for key, counts in sorted(self._counts.items()):
            for bound, count in zip(self.buckets, counts, strict=True):
                le = 'le="' + _number(bound) + '"'
                yield f"{self.name}_bucket{_labels(self.label_names, key, le)} {count}"
            yield f"{self.name}_sum{_labels(self.label_names, key)} {_number(self._sums[key])}"
            yield f"{self.name}_count{_labels(self.label_names, key)} {counts[-1]}"


class Registry:
    def __init__(self) -> None:
        self._metrics: dict[str, _Metric] = {}

    def register(self, metric: _Metric) -> _Metric:
        if metric.name in self._metrics:
            raise ValueError(f"{metric.name} is already registered")
        self._metrics[metric.name] = metric
        return metric

    def counter(self, name: str, help_text: str, labels: Sequence[str] = ()) -> Counter:
        return self.register(Counter(name, help_text, labels))  # type: ignore[return-value]

    def gauge(self, name: str, help_text: str, labels: Sequence[str] = ()) -> Gauge:
        return self.register(Gauge(name, help_text, labels))  # type: ignore[return-value]

    def histogram(self, name: str, help_text: str, labels: Sequence[str] = (),
                  buckets: Sequence[float] = DEFAULT_BUCKETS) -> Histogram:
        return self.register(Histogram(name, help_text, labels, buckets))  # type: ignore[return-value]

    def render(self) -> str:
        return "\n".join(line for metric in self._metrics.values() for line in metric.render()) + "\n"


class Metrics:
    """The application's metrics, in one registry."""

    def __init__(self, registry: Registry | None = None) -> None:
        r = self.registry = registry or Registry()
        self.requests = r.counter("nexusrag_http_requests_total", "HTTP requests by route and status.", ("route", "method", "status"))
        self.request_seconds = r.histogram("nexusrag_http_request_seconds", "HTTP request latency.", ("route", "method"))
        self.in_flight = r.gauge("nexusrag_http_requests_in_flight", "HTTP requests being served.")
        self.rate_limited = r.counter("nexusrag_rate_limited_total", "Requests refused by the rate limiter.", ("route",))
        self.errors = r.counter("nexusrag_errors_total", "Structured errors by code.", ("code",))
        self.graph_runs = r.counter("nexusrag_graph_runs_total", "Graph runs by final status and route.", ("status", "route"))
        self.graph_seconds = r.histogram("nexusrag_graph_run_seconds", "Graph run latency.")
        self.node_seconds = r.histogram("nexusrag_node_seconds", "Time spent in each graph node.", ("node",))
        self.retries = r.counter("nexusrag_graph_retries_total", "Query rewrites spent by the graph.")
        self.provider_errors = r.counter("nexusrag_provider_errors_total", "Failed or timed-out provider calls.", ("provider", "kind"))


REGISTRY = Metrics()


class MetricsSink:
    """A graph run sink that counts runs, statuses, routes, retries and node time."""

    def __init__(self, metrics: Metrics = REGISTRY) -> None:
        self.metrics = metrics

    def record(self, run: GraphRun) -> None:
        m = self.metrics
        status = "error" if run.error else str(run.outputs.get("status") or "unknown")
        m.graph_runs.inc(status=status, route=str(run.outputs.get("route") or "none"))
        m.graph_seconds.observe((run.ended_at - run.started_at).total_seconds())
        m.retries.inc(float(run.metadata.get("retries", 0) or 0))
        for entry in run.trace:
            m.node_seconds.observe(entry.duration_ms / 1000, node=entry.node.value)


class FanoutSink:
    """Send each run to several sinks; one failing sink does not stop the others."""

    def __init__(self, *sinks) -> None:
        self.sinks = [s for s in sinks if s is not None]

    def record(self, run: GraphRun) -> None:
        errors = []
        for sink in self.sinks:
            try:
                sink.record(run)
            except Exception as exc:  # noqa: BLE001 - every sink gets the run; the first error is re-raised
                errors.append(exc)
        if errors:
            raise errors[0]
