import json

import duckdb
import pandas as pd
import pytest

from aidm_semantic_query.plan.node import Limit, SemMap, TableScan
from aidm_semantic_query.sem_ops.sem_map import sem_map
from tests.client.double_client import DoublingClient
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


def test_map() -> None:
    client: DoublingClient = DoublingClient()
    mapped: SemMap = SemMap(
        instruction="Double the id {id}",
        child=make_scan(where="id < 5"),
        client=client,
        output_columns={"test_column": "double the id column"},
    )
    result: pd.DataFrame = pd.DataFrame(
        data=mapped, columns=["id", "name", "test_column"]
    )
    assert len(result) == 4
    assert result["test_column"].tolist() == [2, 4, 6, 8]


INSTRUCTION: str = "Double the id {id}"
OUTPUT_COLUMNS: dict[str, str] = {"test_column": "double the id column"}


def test_sem_map_keeps_rows_and_original_columns() -> None:
    result: pd.DataFrame = sem_map(table, INSTRUCTION, DoublingClient(), OUTPUT_COLUMNS)
    assert list(result.columns) == ["id", "name", "test_column"]
    assert result["name"].tolist() == table["name"].tolist()
    assert result["test_column"].tolist() == [2, 4, 6, 8, 10]


def test_sem_map_does_not_modify_input() -> None:
    before: pd.DataFrame = table.copy()
    sem_map(table, INSTRUCTION, DoublingClient(), OUTPUT_COLUMNS)
    pd.testing.assert_frame_equal(table, before)


def test_sem_map_sends_one_request_per_row() -> None:
    client: DoublingClient = DoublingClient()
    sem_map(table, INSTRUCTION, client, OUTPUT_COLUMNS)
    assert client.stats.calls == len(table)


def test_sem_map_sends_only_named_columns() -> None:
    client: DoublingClient = DoublingClient()
    sem_map(table.head(1), INSTRUCTION, client, OUTPUT_COLUMNS)
    system_prompt: str = client.requests[0][0]["content"]
    user_prompt: str = client.requests[0][1]["content"]
    # The model must be told which keys to return.
    assert "test_column" in system_prompt
    assert "[id]: «1»" in user_prompt
    assert "Alice" not in user_prompt


@pytest.mark.parametrize("instruction", ["Double the id", "Double the price {price}"])
def test_sem_map_rejects_bad_instruction_before_any_request(instruction: str) -> None:
    client: FakeClient = FakeClient()
    with pytest.raises(ValueError):
        sem_map(table, instruction, client, OUTPUT_COLUMNS)
    assert client.stats.calls == 0


def test_sem_map_raises_on_non_json_answer() -> None:
    # Documents today's behaviour: one bad answer fails the whole query.
    with pytest.raises(json.JSONDecodeError):
        sem_map(table, INSTRUCTION, FakeClient(answer="True"), OUTPUT_COLUMNS)


def test_limit_stops_sem_map_early() -> None:
    client: DoublingClient = DoublingClient()
    mapped: SemMap = SemMap(
        instruction=INSTRUCTION,
        child=make_scan(),
        client=client,
        output_columns=OUTPUT_COLUMNS,
    )
    assert len(list(Limit(num_rows=2, child=mapped))) == 2
    assert client.stats.calls == 2
