import json
import logging
import re
from collections.abc import Hashable
from typing import Any

import pandas as pd

from aidm_semantic_query.llm.client import LLMClient, Message

#: Column references in an instruction, e.g. "{reviewText}".
COLUMN_PATTERN: re.Pattern[str] = re.compile(r"\{(\w+)\}")
#: A whole answer wrapped in a Markdown code fence, with or without "json".
CODE_FENCE_PATTERN: re.Pattern[str] = re.compile(
    r"```(?:json)?\s*(.*?)\s*```", re.DOTALL
)

import base64
import mimetypes
from pathlib import Path

IMAGE_SUFFIXES: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp"})


def is_image_path(value: object) -> bool:
    """True if ``value`` is the path of an existing image file."""
    if not isinstance(value, str):
        return False
    path: Path = Path(value)
    return path.suffix.lower() in IMAGE_SUFFIXES and path.is_file()


def image_part(path: Path) -> dict[str, Any]:
    """Encode an image file as an ``image_url`` content part."""
    mime_type: str | None = mimetypes.guess_type(path.name)[0]
    data: str = base64.b64encode(path.read_bytes()).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime_type};base64,{data}"},
    }


def parse_columns(instruction: str, df: pd.DataFrame) -> list[str]:
    """Return the columns named in ``instruction``, in order, without repeats."""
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


def build_messages(
    row: dict[Hashable, Any], columns: list[str], claim: str, system_prompt: str
) -> list[Message]:
    """Build the chat messages for one row; image columns are attached as images."""
    context: str = ""
    images: list[dict[str, Any]] = []
    for column in columns:
        if is_image_path(row[column]):
            images.append(image_part(Path(row[column])))
            context += f"[{column}]: (attached image {len(images)})\n"
        else:
            context += f"[{column}]: «{row[column]}»\n"
    text: str = f"Context:\n{context}\nClaim: {claim}"
    content: str | list[dict[str, Any]] = (
        [{"type": "text", "text": text}, *images] if images else text
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]


def parse_bool_answer(answer: str) -> bool:
    """Map the model's answer to a bool; anything not starting with 'true' is False."""
    # Accepts "True", "true.", " TRUE\n"; rejects "False", "not true", and
    # unparseable answers, which count as False (the row is dropped).
    return answer.strip().lower().startswith("true")


logger: logging.Logger = logging.getLogger(__name__)
MAX_RETRIES: int = 5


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
