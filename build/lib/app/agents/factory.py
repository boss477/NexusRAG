"""Build the configured router from settings."""

from __future__ import annotations

from collections.abc import Callable

from app.agents.decisions import AbstentionPolicy, DecisionProvider
from app.agents.generation import AnswerGenerator, ExtractiveGenerator, LLMGenerator
from app.agents.grading import (
    CorrectiveGrader,
    DecisionGrader,
    GradeThresholds,
    LexicalGrader,
    LLMGrader,
    PassageGrader,
)
from app.agents.laya import DecisionRouter, HttpLayaTransport, LayaDecisionProvider
from app.agents.reflection import DecisionSupport, LexicalSupport, Reflector
from app.agents.rewrite import LLMRewriter, QueryRewriter, RuleBasedRewriter
from app.agents.router import QueryRouter, RuleBasedRouter
from app.agents.vega import SwitchingDecisionProvider, VegaDecisionProvider
from app.config import Settings
from app.retrieval.web import TavilyClient


def build_laya(settings: Settings) -> LayaDecisionProvider:
    if not settings.laya_base_url:
        raise ValueError("LAYA_BASE_URL is required when Laya is the decision provider")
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
    return LayaDecisionProvider(transport, policy)


def build_vega(settings: Settings) -> VegaDecisionProvider:
    return VegaDecisionProvider(
        model=settings.vega_model, long_context_chars=settings.vega_long_context_chars
    )


def build_decision_provider(settings: Settings) -> DecisionProvider | None:
    """Return the configured provider, or None when routing uses the rules alone."""
    kind = settings.decision_provider
    if kind == "rules":
        return None
    if kind == "laya":
        return build_laya(settings)
    if kind == "vega":
        return build_vega(settings)
    if kind == "laya+vega":
        return SwitchingDecisionProvider(
            build_laya(settings), build_vega(settings), max_fast_chars=settings.switch_max_fast_chars
        )
    raise ValueError(f"unknown decision provider: {kind}")


def build_router(settings: Settings) -> QueryRouter:
    """Return the rule router, or a model router with the rules as its fallback."""
    provider = build_decision_provider(settings)
    return RuleBasedRouter() if provider is None else DecisionRouter(provider)


def build_grader(
    settings: Settings, *, llm: Callable[[str], str] | None = None
) -> CorrectiveGrader:
    """Decision provider first (when configured), then an LLM if given, then the lexical baseline."""
    graders: list[PassageGrader] = []
    if settings.grader == "decision":
        provider = build_decision_provider(settings)
        if provider is None:
            raise ValueError("GRADER=decision needs DECISION_PROVIDER set to laya, vega or laya+vega")
        graders.append(DecisionGrader(provider))
    if llm is not None:
        graders.append(LLMGrader(llm))
    graders.append(LexicalGrader())
    thresholds = GradeThresholds(
        relevant=settings.grade_relevant_threshold, irrelevant=settings.grade_irrelevant_threshold
    )
    return CorrectiveGrader(graders, thresholds)


def build_rewriter(settings: Settings, *, llm: Callable[[str], str] | None = None) -> QueryRewriter:
    return RuleBasedRewriter() if llm is None else LLMRewriter(llm)


def build_web_client(settings: Settings) -> TavilyClient | None:
    """Return a Tavily client when the web fallback is on, or None when it is off."""
    if not settings.web_fallback:
        return None
    if not settings.tavily_api_key:
        raise ValueError("TAVILY_API_KEY is required when WEB_FALLBACK=true")
    return TavilyClient(
        settings.tavily_api_key,
        search_depth=settings.tavily_search_depth,
        timeout_seconds=settings.tavily_timeout_seconds,
    )


def build_generator(
    settings: Settings, *, llm: Callable[[str], str] | None = None
) -> AnswerGenerator:
    """An LLM generator when a completion function is given, else the extractive baseline."""
    if llm is None:
        return ExtractiveGenerator()
    return LLMGenerator(llm, max_context_chars=settings.generation_max_context_chars)


def build_reflector(settings: Settings) -> Reflector | None:
    """None when reflection is off; otherwise lexical checks or the decision provider's."""
    if not settings.reflection_enabled:
        return None
    if settings.reflection_checker == "decision":
        provider = build_decision_provider(settings)
        if provider is None:
            raise ValueError("REFLECTION_CHECKER=decision needs a DECISION_PROVIDER")
        checker = DecisionSupport(provider)
    else:
        checker = LexicalSupport()
    return Reflector(checker, min_confidence=settings.reflection_min_confidence)
