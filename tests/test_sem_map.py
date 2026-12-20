import base64
import json
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from aidm_semantic_query.llm.client import Message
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


# I have not started these tasks yet
# --- Missing behaviour -------------------------------------------------------
# Each xfail test below describes something sem_map cannot do yet.
# List them:            uv run python -m pytest tests/test_sem_map.py -rx
# See the real errors:  uv run python -m pytest tests/test_sem_map.py --runxfail
# strict=True: once a feature works, its test is reported as FAILED "XPASS(strict)".
# Delete the xfail marker then, and the test guards the feature from there on.

#: A valid 1x1 PNG, so the image test needs no benchmark data.
PNG_BYTES: bytes = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


class OneBadRowClient(DoublingClient):
    """Doubles the id, but never returns valid JSON for the row with id 2."""

    def complete(self, messages: list[Message]) -> str:
        answer: str = super().complete(messages)
        return "Sorry, I cannot" if "[id]: «2»" in messages[1]["content"] else answer


@pytest.mark.xfail(strict=True, reason="JSON inside a Markdown code fence")
def test_sem_map_accepts_fenced_json() -> None:
    client: FakeClient = FakeClient(answer='```json\n{"test_column": 7}\n```')
    result: pd.DataFrame = sem_map(table.head(1), INSTRUCTION, client, OUTPUT_COLUMNS)
    assert result["test_column"].tolist() == [7]


@pytest.mark.xfail(strict=True, reason="one unparseable answer fails the whole query")
def test_sem_map_bad_answer_does_not_lose_other_rows() -> None:
    # Dropping row 2, giving it a null or retrying it are all fine here.
    # Once you choose one, assert what happens to row 2 as well.
    result: pd.DataFrame = sem_map(
        table, INSTRUCTION, OneBadRowClient(), OUTPUT_COLUMNS
    )
    good_rows: pd.DataFrame = result.loc[result["id"] != 2]
    assert good_rows["id"].tolist() == [1, 3, 4, 5]
    assert good_rows["test_column"].tolist() == [2, 6, 8, 10]


@pytest.mark.xfail(strict=True, reason="empty answer, e.g. token budget ran out")
def test_sem_map_empty_answer_does_not_raise() -> None:
    result: pd.DataFrame = sem_map(
        table, INSTRUCTION, FakeClient(answer=""), OUTPUT_COLUMNS
    )
    assert list(result.columns) == ["id", "name", "test_column"]


@pytest.mark.xfail(strict=True, reason="answer keys are not checked")
@pytest.mark.parametrize(
    "answer",
    [
        pytest.param('{"wrong": 1}', id="wrong_key"),
        pytest.param('{"test_column": 1, "why": "because"}', id="extra_key"),
        pytest.param("[1]", id="list_instead_of_object"),
    ],
)
def test_sem_map_returns_exactly_the_requested_columns(answer: str) -> None:
    result: pd.DataFrame = sem_map(
        table, INSTRUCTION, FakeClient(answer=answer), OUTPUT_COLUMNS
    )
    assert list(result.columns) == ["id", "name", "test_column"]


@pytest.mark.xfail(strict=True, reason="empty input loses the output columns")
def test_sem_map_empty_input_keeps_output_columns() -> None:
    client: FakeClient = FakeClient()
    result: pd.DataFrame = sem_map(table.head(0), INSTRUCTION, client, OUTPUT_COLUMNS)
    assert list(result.columns) == ["id", "name", "test_column"]
    assert result.empty
    assert client.stats.calls == 0


@pytest.mark.xfail(strict=True, reason="output column may overwrite an input column")
def test_sem_map_rejects_output_column_that_already_exists() -> None:
    client: FakeClient = FakeClient(answer='{"name": "x"}')
    with pytest.raises(ValueError):
        sem_map(table, INSTRUCTION, client, {"name": "a new name"})
    assert client.stats.calls == 0


@pytest.mark.xfail(strict=True, reason="str.format fails on literal braces")
def test_sem_map_allows_literal_braces_in_instruction() -> None:
    result: pd.DataFrame = sem_map(
        table,
        'Double the id {id}, for example {"a": 1}',
        DoublingClient(),
        OUTPUT_COLUMNS,
    )
    assert result["test_column"].tolist() == [2, 4, 6, 8, 10]


@pytest.mark.xfail(strict=True, reason="images are sent as a path, not as an image")
def test_sem_map_sends_image_content(tmp_path: Path) -> None:
    # Assumes image columns hold a file path. If you choose another way to mark
    # an image column, change the DataFrame here and keep the assertions.
    image_path: Path = tmp_path / "zebra.png"
    image_path.write_bytes(PNG_BYTES)
    images: pd.DataFrame = pd.DataFrame({"image": [str(image_path)]})
    client: FakeClient = FakeClient(answer='{"animal": "zebra"}')

    sem_map(images, "Name the animal in {image}", client, {"animal": "animal name"})

    content: object = client.requests[0][1]["content"]
    assert isinstance(content, list), "an image needs a list of content parts"
    urls: list[str] = [
        part["image_url"]["url"] for part in content if part["type"] == "image_url"
    ]
    encoded: str = base64.b64encode(PNG_BYTES).decode("ascii")
    assert urls == [f"data:image/png;base64,{encoded}"]
