"""Tests for image columns: the ``{column:image}`` marker decides, values are validated."""

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from aidm_semantic_query.sem_ops.sem_filter import sem_filter
from tests.client.fake_client import FakeClient
from tests.image_fixtures import real_png_bytes

#: PNG signature plus filler; it is only base64-encoded, never decoded.
PNG_BYTES: bytes = real_png_bytes()


def write_png(directory: Path, name: str) -> Path:
    path: Path = directory / name
    path.write_bytes(PNG_BYTES)
    return path


def user_content(client: FakeClient) -> Any:
    """The content of the user message of the first recorded request."""
    return client.requests[0][1]["content"]


def test_marked_png_is_sent_as_image_part(tmp_path: Path, client: FakeClient) -> None:
    image: Path = write_png(tmp_path, "zebra.png")
    df: pd.DataFrame = pd.DataFrame({"photo": [str(image)]})

    sem_filter(df, "Is there a zebra in {photo:image}?", client)

    content: Any = user_content(client)
    assert isinstance(content, list)
    assert content[0]["type"] == "text"
    parts: list[dict[str, Any]] = [p for p in content if p["type"] == "image_url"]
    assert len(parts) == 1
    assert parts[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_marked_missing_file_raises(tmp_path: Path, client: FakeClient) -> None:
    df: pd.DataFrame = pd.DataFrame({"photo": [str(tmp_path / "gone.png")]})

    with pytest.raises(FileNotFoundError, match="photo"):
        sem_filter(df, "Is there a zebra in {photo:image}?", client)
    assert client.requests == []


def test_marked_text_file_raises(tmp_path: Path, client: FakeClient) -> None:
    notes: Path = tmp_path / "notes.txt"
    notes.write_text("hello")
    df: pd.DataFrame = pd.DataFrame({"photo": [str(notes)]})

    with pytest.raises(ValueError, match="photo"):
        sem_filter(df, "Is there a zebra in {photo:image}?", client)


def test_marked_unknown_extension_raises(tmp_path: Path, client: FakeClient) -> None:
    blob: Path = tmp_path / "picture.zzzunknown"
    blob.write_bytes(PNG_BYTES)
    df: pd.DataFrame = pd.DataFrame({"photo": [str(blob)]})

    with pytest.raises(ValueError, match="photo"):
        sem_filter(df, "Is there a zebra in {photo:image}?", client)


@pytest.mark.parametrize("missing", [None, float("nan"), ""])
def test_marked_missing_value_raises(missing: object, client: FakeClient) -> None:
    df: pd.DataFrame = pd.DataFrame({"photo": [missing]}, dtype=object)

    with pytest.raises(ValueError, match="photo"):
        sem_filter(df, "Is there a zebra in {photo:image}?", client)


def test_unmarked_text_column_stays_a_str(client: FakeClient) -> None:
    df: pd.DataFrame = pd.DataFrame({"review": ["Great film"]})

    sem_filter(df, "Is {review} positive?", client)

    assert isinstance(user_content(client), str)


def test_unmarked_image_path_raises_with_hint(
    tmp_path: Path, client: FakeClient
) -> None:
    image: Path = write_png(tmp_path, "zebra.png")
    df: pd.DataFrame = pd.DataFrame({"photo": [str(image)]})

    with pytest.raises(ValueError, match=":image"):
        sem_filter(df, "Is there a zebra in {photo}?", client)


def test_two_marked_columns_give_two_parts_in_order(
    tmp_path: Path, client: FakeClient
) -> None:
    first: Path = tmp_path / "first.png"
    second: Path = tmp_path / "second.png"
    first.write_bytes(real_png_bytes(8, 8))
    second.write_bytes(real_png_bytes(9, 9))
    df: pd.DataFrame = pd.DataFrame({"left": [str(first)], "right": [str(second)]})

    sem_filter(df, "Do {left:image} and {right:image} show the same animal?", client)

    content: Any = user_content(client)
    urls: list[str] = [
        p["image_url"]["url"] for p in content if p["type"] == "image_url"
    ]
    assert len(urls) == 2
    assert urls[0] != urls[1]
    # The text lists the columns in the same order as the attached images.
    assert content[0]["text"].index("[left]") < content[0]["text"].index("[right]")
