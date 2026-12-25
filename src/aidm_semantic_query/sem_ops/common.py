import json
import logging
import re
from collections.abc import Hashable
from typing import Any, Literal, TypedDict

import pandas as pd

from aidm_semantic_query.llm.client import LLMClient, Message

#: Column references in an instruction, e.g. "{reviewText}" or "{ImagePath:image}".
#: The optional ":image" suffix is not captured, so findall still returns bare names.
COLUMN_PATTERN: re.Pattern[str] = re.compile(r"\{(\w+)(?::image)?\}")
#: Column references marked as images, e.g. "{ImagePath:image}"; the name is captured.
IMAGE_COLUMN_PATTERN: re.Pattern[str] = re.compile(r"\{(\w+):image\}")
#: A whole answer wrapped in a Markdown code fence, with or without "json".
CODE_FENCE_PATTERN: re.Pattern[str] = re.compile(
    r"```(?:json)?\s*(.*?)\s*```", re.DOTALL
)

import base64
import math
import mimetypes
from pathlib import Path

import cv2
import numpy as np

IMAGE_SUFFIXES: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp"})
#: Longest side, in pixels, of an image sent to the model. 960 kept accuracy on a 40-row
#: benchmark and ran about 55% faster than full size. Images are never enlarged.
IMAGE_MAX_SIDE: int = 960


class ImageData(TypedDict):
    url: str


class ImageContent(TypedDict):
    type: Literal["image_url"]
    image_url: ImageData


def downscale(image: np.ndarray, max_side: int) -> np.ndarray:
    """Shrink ``image`` so its longest side is at most ``max_side``; never enlarge it."""
    height, width = image.shape[:2]
    scale: float = min(1.0, max_side / max(height, width))
    if scale == 1.0:
        return image
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def encode_image(path: Path, max_side: int = IMAGE_MAX_SIDE) -> ImageContent:
    """Downscale an image file and encode it as an ``image_url`` content part (JPEG)."""
    mime_type: str | None = mimetypes.guess_type(path.name)[0]
    if mime_type is None or not mime_type.startswith("image/"):
        raise ValueError(f"not an image file: {path.name!r} (type {mime_type})")

    image: np.ndarray | None = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"cannot decode image file: {path.name!r}")
    ok, buffer = cv2.imencode(
        ".jpg", downscale(image, max_side), [cv2.IMWRITE_JPEG_QUALITY, 90]
    )
    if not ok:
        raise ValueError(f"cannot encode image file: {path.name!r}")

    data: str = base64.b64encode(buffer.tobytes()).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/jpeg;base64,{data}"},
    }


def parse_columns(instruction: str, df: pd.DataFrame) -> list[str]:
    """Return the columns in the `df` named in ``instruction``, in order, without repeats."""
    # dict.fromkeys drops repeats but keeps the first-seen order.
    columns: list[str] = list(dict.fromkeys(COLUMN_PATTERN.findall(instruction)))
    if not columns:
        raise ValueError(
            f"instruction names no column; write one in braces, e.g. {{reviewText}}: {instruction!r}"
        )
    missing: list[str] = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(
            f"columns {missing} not in DataFrame columns {list(df.columns)}"
        )
    return columns


def marked_image_part(column: str, value: object) -> ImageContent:
    """Encode the file named by a column marked ``{column:image}``, or raise.

    A marked column must never fall back to text: a path sent as text makes the
    model answer without seeing the image, and nothing reports it.
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        raise ValueError(f"image column {column!r} has a missing value ({value!r})")
    if not isinstance(value, (str, Path)):
        raise TypeError(f"image column {column!r} holds {value!r}, not a file path")
    if isinstance(value, str) and not value.strip():
        raise ValueError(f"image column {column!r} has an empty path")
    path: Path = Path(value)
    if not path.is_file():
        raise FileNotFoundError(f"image column {column!r}: file not found: {path}")
    try:
        return encode_image(path)
    except ValueError as error:
        raise ValueError(f"image column {column!r}: {path}: {error}") from error


def check_image_columns(df: pd.DataFrame, image_columns: frozenset[str]) -> None:
    """Validate every marked image cell in ``df`` before any LLM call; raise on the first bad one."""
    for column in image_columns:
        for row_number, value in enumerate(df[column]):
            try:
                marked_image_part(column, value)
            except ValueError as error:
                raise ValueError(f"row {row_number}: {error}") from error
            except FileNotFoundError as error:
                raise FileNotFoundError(f"row {row_number}: {error}") from error


def build_messages(
    row: dict[Hashable, Any],
    columns: list[str],
    claim: str,
    system_prompt: str,
    *,
    image_columns: frozenset[str] = frozenset(),
) -> list[Message]:
    """Build the chat messages for one row.

    Columns in ``image_columns`` (marked ``{name:image}`` in the instruction) are
    attached as images; every other column is sent as text.
    """
    context: str = ""
    image_contents: list[ImageContent] = []
    for column in columns:
        value: Any = row[column]
        if column in image_columns:
            image_contents.append(marked_image_part(column, value))
            context += f"[{column}]: (attached image {len(image_contents)})\n"
            continue
        if (
            isinstance(value, str)
            and Path(value).suffix.lower() in IMAGE_SUFFIXES
            and Path(value).is_file()
        ):
            raise ValueError(
                f"column {column!r} holds the image file {value!r}; "
                f"mark it in the instruction as {{{column}:image}}"
            )
        context += f"[{column}]: «{value}»\n"
    text: str = f"Context:\n{context}\nClaim: {claim}"
    content: str | list[dict[str, Any]]
    if image_contents:
        text_part: dict[str, Any] = {"type": "text", "text": text}
        parts: list[Any] = [text_part, *image_contents]
        content = parts
    else:
        content = text
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]


logger: logging.Logger = logging.getLogger(__name__)
MAX_RETRIES: int = 5  # when a query failed, I retry it recursively (max 5 times)
#: Sent back to the model when its answer is not exactly True or False.
BOOL_FORMAT_REMINDER: str = "Answer with exactly one word: True or False."


def parse_bool_answer(answer: str) -> bool | None:
    """Return the verdict for a clean "True" or "False" answer, or None for anything else."""
    # Accepts "True", "true.", " TRUE\n"; "not true" and prose are None, not False.
    word: str = answer.strip().lower().rstrip(".")
    if word == "true":
        return True
    if word == "false":
        return False
    return None


def strip_code_fence(answer: str) -> str:
    """Return the text inside a Markdown code fence, or the answer unchanged."""
    match: re.Match[str] | None = CODE_FENCE_PATTERN.fullmatch(answer.strip())
    return match.group(1) if match else answer


def parse_json_object(answer: str, keys: list[str]) -> dict[str, Any] | None:
    """Return the requested keys of a JSON answer, or None if it is unusable."""
    try:
        parsed: object = json.loads(strip_code_fence(answer))
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict) or not all(key in parsed for key in keys):
        return None
    return {key: parsed[key] for key in keys}


def complete_json(
    client: LLMClient, messages: list[Message], keys: list[str]
) -> dict[str, Any]:
    """Ask for a JSON object; after MAX_RETRIES failed retries every key is None."""
    conversation: list[Message] = list(messages)
    for attempt in range(1 + MAX_RETRIES):
        answer: str = client.complete(conversation).strip()
        result: dict[str, Any] | None = parse_json_object(answer, keys)
        if result is not None:
            return result
        logger.warning("Unusable JSON (attempt %d): %r", attempt + 1, answer)
        conversation += [
            {"role": "assistant", "content": answer},
            {
                "role": "user",
                "content": f"Return only a JSON object with the keys {keys}.",
            },
        ]
    return dict.fromkeys(keys)


def complete_bool(client: LLMClient, messages: list[Message]) -> bool:
    """Ask for True or False; retry a malformed answer, then drop the row (False) with a warning."""
    conversation: list[Message] = list(messages)
    for attempt in range(1 + MAX_RETRIES):
        answer: str = client.complete(conversation).strip()
        verdict: bool | None = parse_bool_answer(answer)
        if verdict is not None:
            return verdict
        logger.warning("Unusable filter answer (attempt %d): %r", attempt + 1, answer)
        conversation += [
            {"role": "assistant", "content": answer},
            {"role": "user", "content": BOOL_FORMAT_REMINDER},
        ]
    logger.warning(
        "No usable filter answer after %d attempts; row dropped", 1 + MAX_RETRIES
    )
    return False
