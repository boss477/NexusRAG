"""Build the configured router from settings."""

from __future__ import annotations

from app.agents.decisions import AbstentionPolicy
from app.agents.laya import DecisionRouter, HttpLayaTransport, LayaDecisionProvider
from app.agents.router import QueryRouter, RuleBasedRouter
from app.config import Settings


def build_router(settings: Settings) -> QueryRouter:
    """Return the rule router, or a Laya router with the rules as its fallback."""
    if settings.decision_provider == "rules":
        return RuleBasedRouter()
    if settings.decision_provider == "laya":
        if not settings.laya_base_url:
            raise ValueError("LAYA_BASE_URL is required when DECISION_PROVIDER=laya")
        transport = HttpLayaTransport(
            settings.laya_base_url,
            api_key=settings.laya_api_key,
            timeout_seconds=settings.laya_timeout_seconds,
        )
        policy = AbstentionPolicy(
            min_confidence=settings.decision_min_confidence,
            min_margin=settings.decision_min_margin,
            temperature=settings.laya_temperature,
        )
        return DecisionRouter(LayaDecisionProvider(transport, policy))
    raise ValueError(f"unknown decision provider: {settings.decision_provider}")
