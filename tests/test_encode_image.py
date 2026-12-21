"""Tests for encode_image in aidm_semantic_query.sem_ops.common."""

import base64
from pathlib import Path
from typing import Any

import pytest

from aidm_semantic_query.sem_ops.common import encode_image


def test_png_is_encoded_as_data_url(tmp_path: Path) -> None:
    # Arrange: a fake PNG file with known bytes
    image_path: Path = tmp_path / "zebra.png"
    original_bytes: bytes = b"\x89PNG fake"
    image_path.write_bytes(original_bytes)

    # Act
    part: dict[str, Any] = encode_image(image_path)

    # Assert: the content part has the expected shape
    assert part["type"] == "image_url"
    url: str = part["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")

    # The payload after the comma must decode back to the original bytes
    payload: str = url.split(",", 1)[1]
    assert base64.b64decode(payload) == original_bytes


def test_text_file_is_rejected(tmp_path: Path) -> None:
    text_path: Path = tmp_path / "notes.txt"
    text_path.write_text("hello")

    with pytest.raises(ValueError):
        encode_image(text_path)


def test_file_without_extension_is_rejected(tmp_path: Path) -> None:
    # No suffix means mimetypes cannot guess an image type
    bare_path: Path = tmp_path / "image"
    bare_path.write_bytes(b"\x89PNG fake")

    with pytest.raises(ValueError):
        encode_image(bare_path)
