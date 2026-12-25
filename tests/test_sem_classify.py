"""Tests for semantic classify, all with fake clients: no network, no cost."""

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from aidm_semantic_query.llm.client import Message
from aidm_semantic_query.sem_ops.common import MAX_RETRIES
from aidm_semantic_query.sem_ops.sem_classify import match_label, sem_classify
from tests.client.fake_client import FakeClient
from tests.image_fixtures import real_png_bytes

TRACK_LABELS: list[str] = ["Belmont Park", "Saratoga"]
INSTRUCTION: str = "Which racetrack is this? {track_name}"


class ScriptedClient(FakeClient):
    """Fake client that returns the given answers one after another."""

    def __init__(self, scripted_answers: list[str]) -> None:
        super().__init__()
        self.scripted_answers: list[str] = list(scripted_answers)

    def complete(self, messages: list[Message]) -> str:
        super().complete(messages)  # still records the request and counts the call
        return self.scripted_answers.pop(0)


class AnswerByRowClient(FakeClient):
    """Fake client that picks the answer by the row value found in the prompt.

    Rows are sent in parallel, so the order of the calls is not fixed.
    """

    def __init__(self, answer_by_row_value: dict[str, str]) -> None:
        super().__init__()
        self.answer_by_row_value: dict[str, str] = answer_by_row_value

    def complete(self, messages: list[Message]) -> str:
        super().complete(messages)  # still records the request and counts the call
        user_text: str = messages[1]["content"]
        return next(
            answer
            for row_value, answer in self.answer_by_row_value.items()
            if row_value in user_text
        )


def one_row_frame() -> pd.DataFrame:
    return pd.DataFrame({"track_name": ["belmont logo"]})


def classify_one_row(answer: str, labels: list[str] = TRACK_LABELS) -> str | None:
    """Classify a single row whose model answer is ``answer``."""
    result: pd.DataFrame = sem_classify(
        one_row_frame(), INSTRUCTION, labels, FakeClient(answer=answer)
    )
    return result["label"].tolist()[0]


# match_label


@pytest.mark.parametrize(
    "answer_label",
    ["Belmont Park", "belmont park", "BELMONT PARK", "  Belmont Park \n"],
)
def test_match_ignores_case_and_outer_spaces(answer_label: str) -> None:
    assert match_label(answer_label, TRACK_LABELS) == "Belmont Park"


@pytest.mark.parametrize(
    "answer_label",
    ["Belmont", "Belmont Park Racetrack", "Belmont  Park", "Belmont Park.", "", "none"],
)
def test_match_rejects_near_misses(answer_label: str) -> None:
    """Substrings, extra words, inner spaces and punctuation are not a match."""
    assert match_label(answer_label, TRACK_LABELS) is None


@pytest.mark.parametrize("answer_label", [None, 1, True, ["Saratoga"], {"label": "x"}])
def test_match_rejects_values_that_are_not_strings(answer_label: object) -> None:
    assert match_label(answer_label, TRACK_LABELS) is None


def test_match_uses_casefold_for_non_english_letters() -> None:
    # "ß".lower() stays "ß"; only casefold() makes it equal to "SS".
    assert match_label("GROSSE RUNDE", ["Große Runde"]) == "Große Runde"


def test_match_with_labels_differing_only_in_case_returns_the_first() -> None:
    assert match_label("saratoga", ["Saratoga", "SARATOGA"]) == "Saratoga"


def test_a_real_label_called_none_wins_over_the_no_label_marker() -> None:
    """Known ambiguity: "none" cannot mean "no match" if a label has that name."""
    assert match_label("none", ["None", "Saratoga"]) == "None"


# sem_classify: answers from the model


def test_each_row_gets_its_own_answer_in_row_order() -> None:
    df: pd.DataFrame = pd.DataFrame({"track_name": ["row_a", "row_b", "row_c"]})
    client: AnswerByRowClient = AnswerByRowClient(
        {
            "row_a": '{"label": "Saratoga"}',
            "row_b": '{"label": "none"}',
            "row_c": '{"label": "belmont park"}',
        }
    )

    result: pd.DataFrame = sem_classify(df, INSTRUCTION, TRACK_LABELS, client)

    assert result["label"].tolist() == ["Saratoga", None, "Belmont Park"]
    assert client.stats.calls == 3


def test_answer_inside_a_code_fence_is_accepted() -> None:
    assert classify_one_row('```json\n{"label": "Saratoga"}\n```') == "Saratoga"


@pytest.mark.parametrize(
    "answer", ['{"label": null}', '{"label": 3}', '{"label": ["Saratoga"]}']
)
def test_answer_with_a_non_string_label_gives_none(answer: str) -> None:
    assert classify_one_row(answer) is None


def test_label_containing_quotes_and_braces_round_trips() -> None:
    labels: list[str] = ['The "Fair" {Grounds}']
    assert classify_one_row('{"label": "The \\"Fair\\" {Grounds}"}', labels) == labels[0]


def test_unusable_answer_is_retried_until_it_is_usable() -> None:
    client: ScriptedClient = ScriptedClient(
        ["no idea", '{"wrong_key": "x"}', '{"label": "Saratoga"}']
    )

    result: pd.DataFrame = sem_classify(
        one_row_frame(), INSTRUCTION, TRACK_LABELS, client
    )

    assert result["label"].tolist() == ["Saratoga"]
    assert client.stats.calls == 3


def test_row_is_kept_with_none_after_all_retries_fail() -> None:
    client: FakeClient = FakeClient(answer="not json")

    result: pd.DataFrame = sem_classify(
        one_row_frame(), INSTRUCTION, TRACK_LABELS, client
    )

    assert result["label"].tolist() == [None]
    assert client.stats.calls == 1 + MAX_RETRIES


# sem_classify: the DataFrame


def test_empty_frame_keeps_its_columns_and_calls_nothing() -> None:
    client: FakeClient = FakeClient()

    result: pd.DataFrame = sem_classify(
        one_row_frame().iloc[0:0], INSTRUCTION, TRACK_LABELS, client
    )

    assert result.columns.tolist() == ["track_name", "label"]
    assert client.requests == []


def test_input_frame_is_not_modified() -> None:
    df: pd.DataFrame = one_row_frame()

    sem_classify(df, INSTRUCTION, TRACK_LABELS, FakeClient(answer='{"label": "none"}'))

    assert df.columns.tolist() == ["track_name"]


def test_row_index_is_preserved() -> None:
    df: pd.DataFrame = pd.DataFrame({"track_name": ["a", "b"]}, index=[10, 3])

    result: pd.DataFrame = sem_classify(
        df, INSTRUCTION, TRACK_LABELS, FakeClient(answer='{"label": "Saratoga"}')
    )

    assert result.index.tolist() == [10, 3]


def test_existing_output_column_is_replaced() -> None:
    df: pd.DataFrame = pd.DataFrame({"track_name": ["a"], "venue": ["old"]})

    result: pd.DataFrame = sem_classify(
        df,
        INSTRUCTION,
        TRACK_LABELS,
        FakeClient(answer='{"label": "Saratoga"}'),
        output_column="venue",
    )

    assert result.columns.tolist() == ["track_name", "venue"]
    assert result["venue"].tolist() == ["Saratoga"]


# sem_classify: what is sent to the model


def test_prompt_lists_every_label_and_the_row_value() -> None:
    client: FakeClient = FakeClient(answer='{"label": "none"}')

    sem_classify(one_row_frame(), INSTRUCTION, TRACK_LABELS, client)

    system_text: str = client.requests[0][0]["content"]
    user_text: str = client.requests[0][1]["content"]
    assert all(label in system_text for label in TRACK_LABELS)
    assert "belmont logo" in user_text


def test_image_column_is_sent_as_image_and_its_name_is_not_in_the_claim(
    tmp_path: Path,
) -> None:
    image_path: Path = tmp_path / "logo.png"
    image_path.write_bytes(real_png_bytes())
    df: pd.DataFrame = pd.DataFrame({"logo_uri": [str(image_path)]})
    client: FakeClient = FakeClient(answer='{"label": "Saratoga"}')

    sem_classify(df, "Which track is this? {logo_uri:image}", TRACK_LABELS, client)

    parts: list[dict[str, Any]] = client.requests[0][1]["content"]
    assert [part["type"] for part in parts] == ["text", "image_url"]
    claim: str = parts[0]["text"].split("Claim: ")[1]
    assert "logo_uri" not in claim


def test_missing_image_file_raises_before_any_call(tmp_path: Path) -> None:
    df: pd.DataFrame = pd.DataFrame({"logo_uri": [str(tmp_path / "gone.png")]})
    client: FakeClient = FakeClient()

    with pytest.raises(FileNotFoundError, match="logo_uri"):
        sem_classify(df, "Which? {logo_uri:image}", TRACK_LABELS, client)
    assert client.requests == []


@pytest.mark.parametrize(
    "bad_instruction", ["Which track is this?", "Which? {missing_column}"]
)
def test_instruction_without_a_usable_column_raises(bad_instruction: str) -> None:
    with pytest.raises(ValueError):
        sem_classify(one_row_frame(), bad_instruction, TRACK_LABELS, FakeClient())
