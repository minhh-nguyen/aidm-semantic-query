import logging
import re
from collections.abc import Hashable
from typing import Any

import pandas as pd

from aidm_semantic_query.llm.client import Message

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


def parse_bool(answer: str) -> bool:
    """Map the model's answer to a bool; anything not starting with 'true' is False."""
    # Accepts "True", "true.", " TRUE\n"; rejects "False", "not true", and
    # unparseable answers, which count as False (the row is dropped).
    return answer.strip().lower().startswith("true")
