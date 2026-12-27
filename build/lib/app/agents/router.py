"""Route each query to the retrievers that can answer it.

The rule-based router is the baseline. Model routers (Laya from Day 15, Vega from Day 16)
sit in front of it and fall back to it when they are unsure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol


class Route(StrEnum):
    DOCUMENT = "document"
    SQL = "sql"
    WEB = "web"
    MULTIMODAL = "multimodal"
    MEMORY = "memory"
    GRAPH = "graph"


@dataclass(frozen=True)
class RouteDecision:
    route: Route
    confidence: float
    reason: str
    source: str = "rules"

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")


class QueryRouter(Protocol):
    def route(self, query: str) -> RouteDecision: ...


def _words(*patterns: str) -> re.Pattern[str]:
    return re.compile(r"\b(?:" + "|".join(patterns) + r")\b", re.IGNORECASE)


# Checked in this order; the route with the most matches wins and ties go to the earlier rule.
RULES: tuple[tuple[Route, re.Pattern[str]], ...] = (
    (
        Route.MEMORY,
        _words(
            r"remember", r"you said", r"i told you", r"last time", r"earlier",
            r"my preferences?", r"we discussed", r"previous(?:ly)? (?:asked|said)",
        ),
    ),
    (
        Route.SQL,
        _words(
            r"how many", r"count", r"sum", r"total", r"average", r"avg", r"mean", r"median",
            r"maximum", r"minimum", r"max", r"min", r"group(?:ed)? by", r"per (?:month|year|day|region|customer)",
            r"top \d+", r"rows?", r"columns?", r"spreadsheet", r"csv", r"xlsx", r"table",
        ),
    ),
    (
        Route.MULTIMODAL,
        _words(
            r"images?", r"photos?", r"pictures?", r"screenshots?", r"diagrams?", r"charts?",
            r"figures?", r"videos?", r"audio", r"recordings?", r"podcasts?", r"slides?",
            r"scanned", r"handwritten", r"timestamp", r"at \d{1,2}:\d{2}",
        ),
    ),
    (
        Route.WEB,
        _words(
            r"latest", r"today", r"news", r"current(?:ly)?", r"right now", r"this week",
            r"recent(?:ly)?", r"live", r"stock price", r"weather", r"20[2-9]\d",
        ),
    ),
    # Questions that join facts through a shared entity. Last, so ties go to the routes above.
    (
        Route.GRAPH,
        _words(
            r"(?:team|person|group|service|project|company|vendor|system|manager|owner)s? (?:that|who|which)",
            r"reports? to", r"managed by", r"owned by", r"run by", r"depends? on", r"depend(?:s|ing)? upon",
            r"related to", r"connected to", r"relationship", r"linked to", r"works? (?:with|for)",
            r"responsible for", r"in charge of",
        ),
    ),
)


class RuleBasedRouter:
    """Deterministic keyword baseline. Documents are the default route."""

    def __init__(self, default: Route = Route.DOCUMENT) -> None:
        self.default = default

    def route(self, query: str) -> RouteDecision:
        if not query.strip():
            raise ValueError("query must be non-empty")
        best: tuple[Route, list[str]] | None = None
        for route, pattern in RULES:
            matches = [m.group(0).lower() for m in pattern.finditer(query)]
            if matches and (best is None or len(matches) > len(best[1])):
                best = (route, matches)
        if best is None:
            return RouteDecision(self.default, 0.5, "no routing keywords; default route")
        route, matches = best
        confidence = min(0.95, 0.6 + 0.1 * len(matches))
        return RouteDecision(route, confidence, "matched " + ", ".join(sorted(set(matches))))


def make_route_node(router: QueryRouter):
    """Adapt a router into a graph node that writes the route into the state."""

    def route_node(state: dict[str, Any]) -> dict[str, Any]:
        decision = router.route(state["active_query"])
        return {
            "route": decision.route.value,
            "route_confidence": decision.confidence,
            "route_reason": f"{decision.source}: {decision.reason}",
        }

    return route_node


def make_routed_retrieve(searches: dict[str, Any], *, default: str = "document", k: int = 5):
    """Graph node: send the active query to the search function for the chosen route.

    ``searches`` maps a route value ("document", "sql", ...) to ``search(query, k)``. A route with
    no search function falls back to ``default``, so an unbuilt route never stops a query.
    """
    if default not in searches:
        raise ValueError(f"no search function for the default route {default!r}")

    def retrieve_node(state: dict[str, Any]) -> dict[str, Any]:
        search = searches.get(state.get("route") or default, searches[default])
        return {"hits": search(state["active_query"], k)}

    return retrieve_node
