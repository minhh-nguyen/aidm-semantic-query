import json
import logging
import re
from collections.abc import Hashable
from typing import Any

import pandas as pd

from aidm_semantic_query.llm.client import LLMClient, Message

#: Column references in an instruction, e.g. "{reviewText}".
COLUMN_PATTERN: re.Pattern[str] = re.compile(r"\{(\w+)\}")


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
    """Build the chat messages for one row: shared instructions, then context and claim."""
    # Only the named columns are sent; other columns (e.g. scoreSentiment, the
    # benchmark label) would leak the answer to the model.
    context: str = "".join(f"[{column}]: «{row[column]}»\n" for column in columns)
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Context:\n{context}\nClaim: {claim}"},
    ]


def parse_bool_answer(answer: str) -> bool:
    """Map the model's answer to a bool; anything not starting with 'true' is False."""
    # Accepts "True", "true.", " TRUE\n"; rejects "False", "not true", and
    # unparseable answers, which count as False (the row is dropped).
    return answer.strip().lower().startswith("true")


logger: logging.Logger = logging.getLogger(__name__)
MAX_RETRIES: int = 5


def parse_json_object(answer: str, keys: list[str]) -> dict[str, Any] | None:
    """Return the requested keys of a JSON answer, or None if it is unusable."""
    try:
        parsed: object = json.loads(answer)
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
