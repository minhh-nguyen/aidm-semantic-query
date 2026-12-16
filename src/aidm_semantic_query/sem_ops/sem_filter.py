"""Semantic filter: keep the rows of a DataFrame for which a claim holds.

Follows LOTUS: the instruction names columns in braces, for example
"Is this review clearly positive? Review: {reviewText}". Each row is sent as
context, the instruction as the claim, and the model answers True or False.
Basic version: one request per row, sent one after another.
"""

import logging
import re
from collections.abc import Hashable
from typing import Any

import pandas as pd

from aidm_semantic_query.llm.client import LLMClient, Message

#: Column references in an instruction, e.g. "{reviewText}".
COLUMN_PATTERN: re.Pattern[str] = re.compile(r"\{(\w+)\}")

#: Same for every row, so it does not depend on the data.
SYSTEM_PROMPT: str = (
    "You will be given some context and a claim. "
    "Decide whether the claim is true for the given context. "
    "Answer with exactly one word: True or False."
)


def sem_filter(df: pd.DataFrame, instruction: str, client: LLMClient) -> pd.DataFrame:
    """Return the rows of ``df`` for which ``instruction`` holds."""
    columns: list[str] = _parse_columns(instruction, df)
    claim: str = instruction.format(**{column: column for column in columns})
    mask: list[bool] = []
    for row in df.to_dict(orient="records"):
        messages: list[Message] = _build_messages(row, columns, claim)
        answer: str = client.complete(messages)
        mask.append(_parse_bool(answer))

    return df.loc[mask]


def _parse_columns(instruction: str, df: pd.DataFrame) -> list[str]:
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


def _build_messages(
    row: dict[Hashable, Any], columns: list[str], claim: str
) -> list[Message]:
    """Build the chat messages for one row: shared instructions, then context and claim."""
    # Only the named columns are sent; other columns (e.g. scoreSentiment, the
    # benchmark label) would leak the answer to the model.
    context: str = "".join(f"[{column}]: «{row[column]}»\n" for column in columns)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\nClaim: {claim}"},
    ]


def _parse_bool(answer: str) -> bool:
    """Map the model's answer to a bool; anything not starting with 'true' is False."""
    # Accepts "True", "true.", " TRUE\n"; rejects "False", "not true", and
    # unparseable answers, which count as False (the row is dropped).
    return answer.strip().lower().startswith("true")
