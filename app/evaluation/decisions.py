"""Compare decision providers (Laya, Vega, rules) on labelled routing and sufficiency cases.

Accuracy counts an abstention as a miss. Coverage is the share of cases a provider answered,
and selective accuracy is its accuracy on those, so a provider that abstains on hard cases is
not hidden behind one number.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from app.agents.decisions import (
    DecisionProvider,
    DecisionProviderError,
    DecisionQuestion,
    QuestionKind,
)
from app.agents.router import Route


@dataclass(frozen=True)
class LabelledCase:
    state: str
    question: DecisionQuestion
    expected: str


@dataclass(frozen=True)
class DecisionReport:
    provider: str
    cases: int
    accuracy: float
    coverage: float
    selective_accuracy: float
    errors: int
    mean_latency_ms: float


ROUTE_QUESTION = DecisionQuestion(
    "route",
    QuestionKind.CHOICE,
    "Which retrieval path can answer this query?",
    tuple(route.value for route in Route),
)
SUFFICIENT_QUESTION = DecisionQuestion(
    "sufficient", QuestionKind.NOUL, "The passage contains enough information to answer the question."
)

ROUTING_CASES: tuple[LabelledCase, ...] = tuple(
    LabelledCase(query, ROUTE_QUESTION, route.value)
    for query, route in (
        ("What does the onboarding policy say about laptops?", Route.DOCUMENT),
        ("Summarise the security section of the vendor contract.", Route.DOCUMENT),
        ("How many orders did we ship per month last year?", Route.SQL),
        ("What is the average invoice total by region?", Route.SQL),
        ("What is shown in the architecture diagram?", Route.MULTIMODAL),
        ("What did the speaker say at 12:30 in the recording?", Route.MULTIMODAL),
        ("What is the latest Qdrant release?", Route.WEB),
        ("Is there any news about the outage today?", Route.WEB),
        ("What did I tell you about my preferred citation style?", Route.MEMORY),
        ("Remember what we decided last time about chunk size?", Route.MEMORY),
    )
)

SUFFICIENCY_CASES: tuple[LabelledCase, ...] = tuple(
    LabelledCase(state, SUFFICIENT_QUESTION, expected)
    for state, expected in (
        ("Question: When was the policy updated?\nPassage: The policy was last updated on 4 March 2026.", "true"),
        ("Question: Who approves refunds?\nPassage: Refunds above 500 USD are approved by the finance lead.", "true"),
        ("Question: What port does Qdrant use?\nPassage: Qdrant listens on port 6333 for HTTP.", "true"),
        ("Question: When was the policy updated?\nPassage: The policy covers laptops and phones.", "false"),
        ("Question: Who approves refunds?\nPassage: Refunds are processed within ten days.", "false"),
        ("Question: What port does Qdrant use?\nPassage: Qdrant is a vector database written in Rust.", "false"),
    )
)


def evaluate(provider: DecisionProvider, cases: Sequence[LabelledCase]) -> DecisionReport:
    if not cases:
        raise ValueError("cases must not be empty")
    correct = answered = answered_correct = errors = 0
    elapsed = 0.0
    for case in cases:
        started = time.perf_counter()
        try:
            (answer,) = provider.decide(case.state, [case.question])
        except DecisionProviderError:
            errors += 1
            continue
        finally:
            elapsed += time.perf_counter() - started
        if answer.abstained:
            continue
        answered += 1
        if answer.label == case.expected:
            correct += 1
            answered_correct += 1
    total = len(cases)
    return DecisionReport(
        provider=provider.name,
        cases=total,
        accuracy=correct / total,
        coverage=answered / total,
        selective_accuracy=answered_correct / answered if answered else 0.0,
        errors=errors,
        mean_latency_ms=elapsed * 1000 / total,
    )


def compare_providers(
    providers: Sequence[DecisionProvider], cases: Sequence[LabelledCase]
) -> Mapping[str, DecisionReport]:
    return {provider.name: evaluate(provider, cases) for provider in providers}
