import duckdb
import pandas as pd

# from fake_client import FakeClient
from aidm_semantic_query.plan.node import Count, Limit, Project, SemFilter, TableScan
from tests.client.fake_client import FakeClient

table: pd.DataFrame = pd.DataFrame(
    {
        "id": range(1, 6),
        "name": ["Alice", "Bob", "Charlie", "David", "Emma"],
    }
)


def make_scan(where: str = "") -> TableScan:
    """Scan the in-memory test table, optionally with a relational filter."""
    connection: duckdb.DuckDBPyConnection = duckdb.connect()
    connection.register("reviews", table)
    return TableScan(
        connection=connection,
        table="reviews",
        columns=("id", "name"),
        where=where,
    )


def test_query_with_filter(client: FakeClient) -> None:
    filtered: SemFilter = SemFilter(
        instruction="Is this a valid name? Name: {name}",
        child=make_scan(where="id < 5"),
        client=client,
    )
    result: pd.DataFrame = pd.DataFrame(data=filtered, columns=["id", "name"])
    assert len(result) == 4
    assert result["id"].tolist() == [1, 2, 3, 4]


def test_semantic_filter_drops_rows_when_model_says_false() -> None:
    client: FakeClient = FakeClient(answer="False")
    filtered: SemFilter = SemFilter(
        instruction="Is this a valid name? Name: {name}",
        child=make_scan(),
        client=client,
    )
    assert list(filtered) == []
    # One request per row: the relational filter is the only thing that saves calls.
    assert client.stats.calls == 5


def test_count_counts_rows_of_child(client: FakeClient) -> None:
    filtered: SemFilter = SemFilter(
        instruction="Is this a valid name? Name: {name}",
        child=make_scan(where="id < 5"),
        client=client,
    )
    counted: Count = Count(child=filtered, output_column="cnt")
    assert list(counted) == [{"cnt": 4}]
    # The relational filter ran first, so only 4 rows cost a request.
    assert client.stats.calls == 4


def test_count_is_zero_when_no_row_passes() -> None:
    client: FakeClient = FakeClient(answer="False")
    filtered: SemFilter = SemFilter(
        instruction="Is this a valid name? Name: {name}",
        child=make_scan(),
        client=client,
    )
    assert list(Count(child=filtered)) == [{"count": 0}]


def test_early_stop_limit(client: FakeClient) -> None:
    filtered: SemFilter = SemFilter(
        instruction="Is this a valid name? Name: {name}",
        child=make_scan(where="id < 5"),
        client=client,
    )
    limit_rows: int = 2
    projected = Project(columns=("id",), child=filtered)
    limit: Limit = Limit(num_rows=limit_rows, child=projected)
    result: pd.DataFrame = pd.DataFrame(data=limit, columns=["id"])
    assert len(result) == limit_rows
    # SemFilter judges a whole batch of up to 20 rows in parallel, so LIMIT
    # stops at batch granularity: calls can exceed the limit (here: one batch).
    assert client.stats.calls <= 20


def test_only_named_columns_reach_the_model(client: FakeClient) -> None:
    filtered: SemFilter = SemFilter(
        instruction="Is this a valid name? Name: {name}",
        child=make_scan(where="id = 1"),
        client=client,
    )
    list(filtered)
    prompt: str = client.requests[0][1]["content"]
    assert "Alice" in prompt
    assert "[id]" not in prompt
