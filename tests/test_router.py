import pytest

from app.agents import Route, RouteDecision, RuleBasedRouter, make_route_node
from app.graph import GraphNodes, build_graph, initial_state


@pytest.mark.parametrize(
    ("query", "route"),
    [
        ("What does the onboarding policy say about laptops?", Route.DOCUMENT),
        ("How many orders per month did we ship, and what was the average total?", Route.SQL),
        ("What is shown in the architecture diagram screenshot?", Route.MULTIMODAL),
        ("What did the speaker say at 12:30 in the recording?", Route.MULTIMODAL),
        ("What is the latest news on the Qdrant release today?", Route.WEB),
        ("Remember my preferences from last time?", Route.MEMORY),
    ],
)
def test_rule_router_picks_expected_route(query: str, route: Route) -> None:
    decision = RuleBasedRouter().route(query)
    assert decision.route is route
    assert decision.source == "rules"
    assert 0.5 <= decision.confidence <= 0.95


def test_rule_router_default_has_low_confidence_and_says_why() -> None:
    decision = RuleBasedRouter().route("Explain reciprocal rank fusion")
    assert decision == RouteDecision(Route.DOCUMENT, 0.5, "no routing keywords; default route")


def test_rule_router_uses_word_boundaries() -> None:
    # "summary" contains "sum" and "account" contains "count", neither is an aggregation.
    assert RuleBasedRouter().route("Give me a summary of the account terms").route is Route.DOCUMENT


def test_rule_router_rejects_empty_query_and_bad_confidence() -> None:
    with pytest.raises(ValueError):
        RuleBasedRouter().route("  ")
    with pytest.raises(ValueError):
        RouteDecision(Route.DOCUMENT, 1.5, "x")


def test_route_node_writes_decision_into_graph_state() -> None:
    nodes = GraphNodes(
        route=make_route_node(RuleBasedRouter()),
        retrieve=lambda state: {"hits": []},
        grade=lambda state: {"relevant": []},
        rewrite=lambda state: {},
        generate=lambda state: {"answer": None},
    )
    result = build_graph(nodes)(initial_state("total revenue per region", max_retries=0))
    assert result["route"] == "sql"
    assert result["route_reason"].startswith("rules: matched")
    assert result["trace"][0].detail["route"] == "sql"
