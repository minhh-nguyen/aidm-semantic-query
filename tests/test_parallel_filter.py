"""SemFilter judges rows in parallel batches; output order must match input order."""

import re
from typing import Any

from aidm_semantic_query.llm.client import Message
from aidm_semantic_query.plan.node import Row, SemFilter
from tests.client.fake_client import FakeClient

INSTRUCTION: str = "Is this id even? Id: {id}"
ROW_COUNT: int = 45


class EvenIdClient(FakeClient):
    """Answers True for even ids, False for odd ids, based on the prompt text."""

    def complete(self, messages: list[Message]) -> str:
        content: Any = messages[1]["content"]
        text: str = content if isinstance(content, str) else content[0]["text"]
        self.requests.append(messages)
        with self._stats_lock:
            self.stats.calls += 1
        # The claim has no digits, so the last number in the prompt is the row id.
        identifier: int = int(re.findall(r"\d+", text)[-1])
        return "True" if identifier % 2 == 0 else "False"


def make_rows() -> list[Row]:
    return [{"id": identifier} for identifier in range(ROW_COUNT)]


def test_kept_rows_keep_input_order() -> None:
    client: EvenIdClient = EvenIdClient()
    kept: list[Row] = list(
        SemFilter(instruction=INSTRUCTION, child=make_rows(), client=client)
    )
    assert [row["id"] for row in kept] == [i for i in range(ROW_COUNT) if i % 2 == 0]


def test_one_call_per_row() -> None:
    client: EvenIdClient = EvenIdClient()
    list(SemFilter(instruction=INSTRUCTION, child=make_rows(), client=client))
    assert client.stats.calls == ROW_COUNT
