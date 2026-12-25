"""Tests for sem_join and the SemJoin node, all with fake clients: no network, no cost."""

import re
from collections.abc import Iterator
from typing import Any

import pandas as pd
import pytest

from aidm_semantic_query.llm.client import Message
from aidm_semantic_query.plan.node import Row, SemFilter, SemJoin
from aidm_semantic_query.sem_ops.sem_join import sem_join
from tests.client.fake_client import FakeClient

CONDITION: str = "Is {right_id} a multiple of {left_id}?"


class MultipleClient(FakeClient):
    """Answers True when right_id is a multiple of left_id, read from the prompt."""

    def complete(self, messages: list[Message]) -> str:
        content: Any = messages[1]["content"]
        text: str = content if isinstance(content, str) else content[0]["text"]
        left_id: int = int(re.search(r"\[left_id\]: «(\d+)»", text)[1])  # type: ignore[index]
        right_id: int = int(re.search(r"\[right_id\]: «(\d+)»", text)[1])  # type: ignore[index]
        with self._stats_lock:
            self.requests.append(messages)
            self.stats.calls += 1
        return "True" if right_id % left_id == 0 else "False"


class CountingNode:
    """Node that yields fixed rows and counts how many times it is iterated."""

    def __init__(self, rows: list[Row]) -> None:
        self.rows: list[Row] = rows
        self.times_iterated: int = 0

    def __iter__(self) -> Iterator[Row]:
        self.times_iterated += 1
        yield from self.rows


def make_left() -> list[Row]:
    return [{"left_id": identifier} for identifier in (1, 2, 3)]


def make_right() -> list[Row]:
    return [{"right_id": identifier} for identifier in range(1, 7)]


def expected_pairs(left: list[Row], right: list[Row]) -> list[tuple[int, int]]:
    """Matching pairs in the order the node must produce them: left-major."""
    return [
        (l["left_id"], r["right_id"])
        for l in left
        for r in right
        if r["right_id"] % l["left_id"] == 0
    ]


def make_join(
    left: list[Row], right: list[Row], client: FakeClient, strategy: str = "auto"
) -> SemJoin:
    return SemJoin(
        left_node=left,
        right_node=right,
        condition=CONDITION,
        client=client,
        strategy=strategy,  # type: ignore[arg-type]
    )


def test_sem_join_yields_exactly_the_matching_pairs() -> None:
    client: MultipleClient = MultipleClient()
    result: list[Row] = list(make_join(make_left(), make_right(), client))

    pairs: list[tuple[int, int]] = [(r["left_id"], r["right_id"]) for r in result]
    assert pairs == expected_pairs(make_left(), make_right())


def test_sem_join_keeps_pair_order_with_more_pairs_than_the_window() -> None:
    """3 x 40 = 120 pairs, far more than the 20 in flight; order must still hold."""
    left: list[Row] = make_left()
    right: list[Row] = [{"right_id": identifier} for identifier in range(1, 41)]
    result: list[Row] = list(make_join(left, right, MultipleClient()))

    pairs: list[tuple[int, int]] = [(r["left_id"], r["right_id"]) for r in result]
    assert pairs == expected_pairs(left, right)


def test_sem_join_sends_one_request_per_pair() -> None:
    client: MultipleClient = MultipleClient()
    list(make_join(make_left(), make_right(), client))

    assert client.stats.calls == len(make_left()) * len(make_right())


@pytest.mark.parametrize("empty_side", ["left", "right"])
def test_sem_join_with_an_empty_side_sends_no_request(empty_side: str) -> None:
    client: MultipleClient = MultipleClient()
    left: list[Row] = [] if empty_side == "left" else make_left()
    right: list[Row] = [] if empty_side == "right" else make_right()

    assert list(make_join(left, right, client)) == []
    assert client.stats.calls == 0


def test_sem_join_runs_each_side_only_once() -> None:
    """A nested loop over the right node would re-run its sub-plan for every left row."""
    left: CountingNode = CountingNode(make_left())
    right: CountingNode = CountingNode(make_right())
    node: SemJoin = SemJoin(
        left_node=left, right_node=right, condition=CONDITION, client=MultipleClient()
    )
    list(node)

    assert (left.times_iterated, right.times_iterated) == (1, 1)


def test_sem_join_does_not_rerun_a_semantic_sub_plan_per_left_row() -> None:
    """Each right row is judged by the child SemFilter once, not once per left row."""
    right_child: SemFilter = SemFilter(
        instruction="Is {right_id} a positive number?",
        child=make_right(),
        client=FakeClient("True"),
    )
    child_client: FakeClient = right_child.client  # type: ignore[assignment]
    list(
        SemJoin(
            left_node=make_left(),
            right_node=right_child,
            condition=CONDITION,
            client=MultipleClient(),
        )
    )

    assert child_client.stats.calls == len(make_right())


def test_sem_join_rejects_a_column_name_shared_by_both_sides() -> None:
    left: list[Row] = [{"id": 1}]
    right: list[Row] = [{"id": 2}]
    client: FakeClient = FakeClient()

    with pytest.raises(ValueError, match="both tables"):
        list(make_join(left, right, client))
    assert client.stats.calls == 0


@pytest.mark.parametrize("strategy", ["classify", "embedding"])
def test_sem_join_rejects_a_strategy_that_is_not_implemented(strategy: str) -> None:
    client: FakeClient = FakeClient()

    with pytest.raises(NotImplementedError):
        list(make_join(make_left(), make_right(), client, strategy))
    assert client.stats.calls == 0


def test_node_and_operator_agree() -> None:
    """The parallel node and the sequential baseline must return the same pairs."""
    node_rows: list[Row] = list(make_join(make_left(), make_right(), MultipleClient()))
    operator_df: pd.DataFrame = sem_join(
        pd.DataFrame(make_left()),
        pd.DataFrame(make_right()),
        CONDITION,
        MultipleClient(),
    )

    assert node_rows == operator_df.to_dict(orient="records")


def test_sem_join_operator_rejects_a_shared_column_name() -> None:
    with pytest.raises(ValueError, match="both tables"):
        sem_join(
            pd.DataFrame([{"id": 1}]),
            pd.DataFrame([{"id": 2}]),
            "Same? {id}",
            FakeClient(),
        )
