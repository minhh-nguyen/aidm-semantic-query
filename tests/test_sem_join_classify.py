"""Tests for the classify strategy of the semantic join: fake client, real tiny images."""

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from aidm_semantic_query.llm.client import Message
from aidm_semantic_query.sem_ops import sem_join as sem_join_module
from aidm_semantic_query.sem_ops.sem_join import JoinStrategy, sem_join
from tests.client.fake_client import FakeClient
from tests.image_fixtures import real_png_bytes

CONDITION: str = "Does the image show the logo of {Airline}? {uri:image}"


class LogoClient(FakeClient):
    """Says which candidates an image shows, looked up by the image width.

    The prompt holds the image itself, not its file name, so each test image gets
    its own width and the client reads it back from the encoded data.
    """

    def __init__(self, airlines_by_image: dict[str, list[str]]) -> None:
        super().__init__()
        self.airlines_by_image: dict[str, list[str]] = airlines_by_image

    def complete(self, messages: list[Message]) -> str:
        super().complete(messages)  # records the request and counts the call
        image_url: str = messages[1]["content"][1]["image_url"]["url"]
        candidates: list[str] = re.findall(
            r"'([^']+)'", messages[0]["content"].split("Candidates: ")[1]
        )
        shown: list[str] = self.airlines_by_image.get(image_url, [])
        return json.dumps({name: name in shown for name in candidates})


def make_images(directory: Path, count: int) -> list[str]:
    paths: list[str] = []
    for number in range(count):
        path: Path = directory / f"logo_{number}.png"
        path.write_bytes(real_png_bytes(width=8 + number))
        paths.append(str(path))
    return paths


def make_client(shown: dict[str, list[str]]) -> LogoClient:
    """Key the answers by the data URL the engine will send for each file."""
    from aidm_semantic_query.sem_ops.common import encode_image

    return LogoClient(
        {
            encode_image(Path(path))["image_url"]["url"]: airlines
            for path, airlines in shown.items()
        }
    )


def airlines(*names: str) -> pd.DataFrame:
    return pd.DataFrame({"Airline": list(names), "code": range(len(names))})


def pairs(result: pd.DataFrame) -> list[tuple[str, str]]:
    return [
        (name, Path(uri).name) for name, uri in zip(result["Airline"], result["uri"])
    ]


def test_one_request_per_image_and_the_same_pairs_as_the_labels(tmp_path: Path) -> None:
    images: list[str] = make_images(tmp_path, 3)
    client: LogoClient = make_client({images[0]: ["Delta"], images[2]: ["Saudia"]})

    result: pd.DataFrame = sem_join(
        airlines("Delta", "Saudia"), pd.DataFrame({"uri": images}), CONDITION, client
    )

    assert pairs(result) == [("Delta", "logo_0.png"), ("Saudia", "logo_2.png")]
    assert client.stats.calls == 3  # AUTO picked classify: 3 images, not 2 x 3 pairs


def test_one_image_can_match_several_labels(tmp_path: Path) -> None:
    images: list[str] = make_images(tmp_path, 1)
    client: LogoClient = make_client({images[0]: ["Delta", "Saudia"]})

    result: pd.DataFrame = sem_join(
        airlines("Delta", "Saudia"), pd.DataFrame({"uri": images}), CONDITION, client
    )

    assert pairs(result) == [("Delta", "logo_0.png"), ("Saudia", "logo_0.png")]


def test_duplicate_labels_keep_every_original_row(tmp_path: Path) -> None:
    images: list[str] = make_images(tmp_path, 2)
    client: LogoClient = make_client({images[0]: ["Delta"]})

    result: pd.DataFrame = sem_join(
        airlines("Delta", "Delta", "Saudia"),
        pd.DataFrame({"uri": images}),
        CONDITION,
        client,
    )

    assert list(result["code"]) == [0, 1]


def test_the_image_side_may_be_on_the_left(tmp_path: Path) -> None:
    images: list[str] = make_images(tmp_path, 2)
    client: LogoClient = make_client({images[1]: ["Saudia"]})

    result: pd.DataFrame = sem_join(
        pd.DataFrame({"uri": images}), airlines("Delta", "Saudia"), CONDITION, client
    )

    assert pairs(result) == [("Saudia", "logo_1.png")]
    assert client.stats.calls == 2


def test_no_match_gives_an_empty_frame_with_all_columns(tmp_path: Path) -> None:
    images: list[str] = make_images(tmp_path, 2)

    result: pd.DataFrame = sem_join(
        airlines("Delta", "Saudia"),
        pd.DataFrame({"uri": images}),
        CONDITION,
        make_client({}),
    )

    assert result.empty
    assert list(result.columns) == ["Airline", "code", "uri"]


def test_long_label_lists_are_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sem_join_module, "LABELS_PER_CALL", 2)
    images: list[str] = make_images(tmp_path, 1)
    client: LogoClient = make_client({images[0]: ["C"]})

    result: pd.DataFrame = sem_join(
        airlines("A", "B", "C"), pd.DataFrame({"uri": images}), CONDITION, client
    )

    assert pairs(result) == [("C", "logo_0.png")]
    assert client.stats.calls == 2


def test_nested_can_still_be_forced(tmp_path: Path) -> None:
    images: list[str] = make_images(tmp_path, 3)
    client: FakeClient = FakeClient("False")

    sem_join(
        airlines("Delta", "Saudia"),
        pd.DataFrame({"uri": images}),
        CONDITION,
        client,
        strategy=JoinStrategy.NESTED,
    )

    assert client.stats.calls == 6


@pytest.mark.parametrize("unusable_strategy", ["classify", "typo"])
def test_unusable_strategy_fails_before_any_request(unusable_strategy: str) -> None:
    client: FakeClient = FakeClient()
    text_left: pd.DataFrame = pd.DataFrame({"first": ["a"]})
    text_right: pd.DataFrame = pd.DataFrame({"second": ["b"]})

    with pytest.raises(ValueError):
        sem_join(
            text_left,
            text_right,
            "{first} equals {second}",
            client,
            strategy=unusable_strategy,  # type: ignore[arg-type]
        )
    assert client.stats.calls == 0


def test_answer_values_that_are_not_true_do_not_match(tmp_path: Path) -> None:
    images: list[str] = make_images(tmp_path, 1)
    answer: dict[str, Any] = {"Delta": "false", "Saudia": "maybe"}

    result: pd.DataFrame = sem_join(
        airlines("Delta", "Saudia"),
        pd.DataFrame({"uri": images}),
        CONDITION,
        FakeClient(json.dumps(answer)),
    )

    assert result.empty
