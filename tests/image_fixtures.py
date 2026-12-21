"""Helpers that make small, real image files for tests (the encoder decodes them)."""

import cv2
import numpy as np


def real_png_bytes(width: int = 8, height: int = 8) -> bytes:
    """Return the bytes of a valid PNG of the given size."""
    image: np.ndarray = np.zeros((height, width, 3), dtype=np.uint8)
    ok, buffer = cv2.imencode(".png", image)
    assert ok
    return buffer.tobytes()
