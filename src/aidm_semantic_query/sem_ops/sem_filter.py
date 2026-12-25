"""Semantic filter: keep the rows of a DataFrame for which a claim holds.

Follows LOTUS: the instruction names columns in braces, for example
"Is this review clearly positive? Review: {reviewText}". Each row is sent as
context, the instruction as the claim, and the model answers True or False.
Use threda pool to send requests parallel
"""

from collections.abc import Hashable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pandas as pd

from aidm_semantic_query.llm.client import LLMClient, Message
from aidm_semantic_query.sem_ops.common import (
    COLUMN_PATTERN,
    IMAGE_COLUMN_PATTERN,
    build_messages,
    complete_bool,
    parse_columns,
)

#: Same for every row, so it does not depend on the data.
FILTER_PROMPT: str = (
    "You will be given some context and a claim. "
    "Decide whether the claim is true for the given context. "
    "Answer with exactly one word: True or False."
)


def sem_filter(df: pd.DataFrame, instruction: str, client: LLMClient) -> pd.DataFrame:
    """Return the rows of ``df`` for which ``instruction`` holds."""
    columns: list[str] = parse_columns(instruction, df)
    # Read the ":image" markers before COLUMN_PATTERN.sub strips them.
    image_columns: frozenset[str] = frozenset(IMAGE_COLUMN_PATTERN.findall(instruction))
    # Not str.format: it treats every {} as a placeholder, so a literal example such
    # as {"stars": 5} raises KeyError. Only {column_name} is replaced here.
    # Image placeholders vanish from the claim: their column name must not reach the prompt.
    claim: str = COLUMN_PATTERN.sub(
        lambda match: "" if match[1] in image_columns else match[1], instruction
    )

    def build_message_parallel(row: dict[Hashable, Any]) -> bool:
        messages: list[Message] = build_messages(
            row, columns, claim, FILTER_PROMPT, image_columns=image_columns
        )
        return complete_bool(client, messages)

    with ThreadPoolExecutor(max_workers=20) as executor:
        mask: list[bool] = list(
            executor.map(build_message_parallel, df.to_dict(orient="records"))
        )

    return df.loc[mask]
