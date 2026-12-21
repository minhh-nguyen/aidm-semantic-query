"""Images are downscaled to IMAGE_MAX_SIDE before they reach the model."""

import base64
from pathlib import Path

import cv2
import numpy as np
import pytest

from aidm_semantic_query.sem_ops.common import IMAGE_MAX_SIDE, encode_image
from tests.image_fixtures import real_png_bytes


def decoded_shape(image_path: Path) -> tuple[int, int]:
    url: str = encode_image(image_path)["image_url"]["url"]
    payload: bytes = base64.b64decode(url.split(",", 1)[1])
    decoded: np.ndarray | None = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    return int(decoded.shape[0]), int(decoded.shape[1])


def test_large_image_is_shrunk_to_max_side(tmp_path: Path) -> None:
    image_path: Path = tmp_path / "wide.png"
    image_path.write_bytes(real_png_bytes(IMAGE_MAX_SIDE * 2, IMAGE_MAX_SIDE))
    height, width = decoded_shape(image_path)
    assert width == IMAGE_MAX_SIDE
    assert height == IMAGE_MAX_SIDE // 2


def test_small_image_is_not_enlarged(tmp_path: Path) -> None:
    image_path: Path = tmp_path / "tiny.png"
    image_path.write_bytes(real_png_bytes(40, 30))
    assert decoded_shape(image_path) == (30, 40)


def test_undecodable_image_raises(tmp_path: Path) -> None:
    image_path: Path = tmp_path / "broken.png"
    image_path.write_bytes(b"\x89PNG fake")
    with pytest.raises(ValueError, match="cannot decode"):
        encode_image(image_path)
