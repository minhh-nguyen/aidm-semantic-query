"""Tests for encode_image in aidm_semantic_query.sem_ops.common."""

import base64
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from aidm_semantic_query.sem_ops.common import ImageContent, encode_image
from tests.image_fixtures import real_png_bytes


def test_png_is_encoded_as_jpeg_data_url(tmp_path: Path) -> None:
    # Arrange: a real 8x8 PNG, so the encoder can decode it
    image_path: Path = tmp_path / "zebra.png"
    image_path.write_bytes(real_png_bytes(8, 8))

    # Act
    part: ImageContent = encode_image(image_path)

    # Assert: the content part is a JPEG data URL of the same size (never enlarged)
    assert part["type"] == "image_url"
    url: str = part["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    payload: bytes = base64.b64decode(url.split(",", 1)[1])
    decoded: np.ndarray | None = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape[:2] == (8, 8)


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
