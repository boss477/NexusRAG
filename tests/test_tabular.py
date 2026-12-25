from pathlib import Path

import pytest

from app.retrieval.tabular import (
    LLMToSQL,
    RuleBasedSQL,
    SQLError,
    TableStore,
    identifier,
    make_sql_search,
)
from app.schemas.documents import Modality

CSV = """Order ID,Region,Month,Refund Amount
1,North,Jan,120.50
2,South,Jan,80
3,North,Feb,300
4,East,Feb,
5,South,Mar,45.25
"""


@pytest.fixture()
def store(tmp_path: Path) -> TableStore:
    path = tmp_path / "refunds.csv"
    path.write_text(CSV, encoding="utf-8")
    s = TableStore()
    s.load_csv(path)
    return s


def test_csv_loads_with_types_and_registry(store: TableStore) -> None:
    info = store.tables["refunds"]
    assert dict(info.columns) == {"order_id": "INTEGER", "region": "TEXT", "month": "TEXT", "refund_amount": "REAL"}
    assert info.rows == 5 and info.source == "refunds.csv"
    assert "refunds(order_id INTEGER" in store.schema()
    assert identifier("2024 Sales") == "c_2024_sales"


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("How many refunds are there?", [(5,)]),
        ("What is the total refund amount?", [(545.75,)]),
        ("Total refund amount by region", [("North", 420.5), ("South", 125.25), ("East", None)]),
        ("What is the highest refund amount?", [(300.0,)]),
    ],
)
def test_rule_based_sql_answers_aggregations(store: TableStore, question, expected) -> None:
    sql = RuleBasedSQL().translate(question, store)
    assert store.run(sql).rows == expected


def test_only_read_only_single_selects_run(store: TableStore) -> None:
    for sql in (
        "DELETE FROM refunds",
        "SELECT 1; DROP TABLE refunds",
        "SELECT * FROM refunds WHERE 1=1 UNION SELECT name, 1, 1, 1 FROM sqlite_master",
        "PRAGMA table_info(refunds)",
        "SELECT 1",
    ):
        with pytest.raises(SQLError):
            store.run(sql)
    assert store.run('SELECT COUNT(*) FROM "refunds"').rows == [(5,)]


def test_sql_hits_cite_the_query_and_source(store: TableStore) -> None:
    search = make_sql_search(store, [RuleBasedSQL()])
    (hit,) = search("How many refunds per month?")
    assert hit.chunk.modality is Modality.TABLE and hit.chunk.source == "refunds.csv"
    assert hit.chunk.metadata["sql"].startswith('SELECT "month", COUNT(*)')
    assert hit.chunk.metadata["tables"] == "refunds" and hit.chunk.metadata["rows"] == "3"
    assert "Jan | 2" in hit.chunk.text


def test_llm_sql_is_validated_and_falls_through(store: TableStore) -> None:
    sneaky = LLMToSQL(lambda p: "```sql\nDROP TABLE refunds\n```")
    good = LLMToSQL(lambda p: 'SELECT AVG("refund_amount") FROM "refunds"')
    assert sneaky.translate("q", store) == "DROP TABLE refunds"
    (hit,) = make_sql_search(store, [sneaky, good])("average refund?")
    assert hit.chunk.metadata["sql"] == 'SELECT AVG("refund_amount") FROM "refunds"'
    assert store.run('SELECT COUNT(*) FROM "refunds"').rows == [(5,)]
    assert make_sql_search(store, [LLMToSQL(lambda p: "")])("q") == []


def test_sql_route_reaches_the_table_store_in_the_graph(store: TableStore) -> None:
    from app.agents import RuleBasedRouter, make_route_node, make_routed_retrieve
    from app.graph import GraphNodes, Status, build_graph, initial_state

    searches = {"document": lambda q, k: [], "sql": make_sql_search(store, [RuleBasedSQL()])}
    nodes = GraphNodes(
        route=make_route_node(RuleBasedRouter()),
        retrieve=make_routed_retrieve(searches),
        grade=lambda s: {"relevant": s["hits"]},
        rewrite=lambda s: {},
        generate=lambda s: {"answer": s["relevant"][0].chunk.text if s["relevant"] else None},
    )
    result = build_graph(nodes)(initial_state("What is the total refund amount per region?", max_retries=0))
    assert result["route"] == "sql" and result["status"] is Status.ANSWERED
    assert "North | 420.5" in result["answer"]
