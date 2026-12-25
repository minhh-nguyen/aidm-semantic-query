"""Semantic classify: assign each row one label from a fixed list.

The instruction names the columns to read, e.g. "Which airline is this? {uri:image}";
they can hold text or images. A row gets None if no label fits.
One request per row. The labels come from the other table of JOIN operator
"""

import json
from collections.abc import Hashable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pandas as pd

from aidm_semantic_query.llm.client import LLMClient, Message
from aidm_semantic_query.sem_ops.common import (
    COLUMN_PATTERN,
    IMAGE_COLUMN_PATTERN,
    build_messages,
    complete_json,
    parse_columns,
)

NO_LABEL: str = "none"


def match_label(answer_label: object, labels: list[str]) -> str | None:
    """Return the label the model meant, spelled as in ``labels``, or None."""
    if type(answer_label) is not str:
        return None
    for label in labels:
        if label.strip().casefold() == answer_label.strip().casefold():
            return label
    return None


def sem_classify(
    df: pd.DataFrame,
    instruction: str,
    labels: list[str],
    client: LLMClient,
    output_column: str = "label",  # column which contains result
) -> pd.DataFrame:
    """Return a copy of ``df`` with the matching label, or None, for each row."""
    columns: list[str] = parse_columns(instruction, df)
    image_columns: frozenset[str] = frozenset(IMAGE_COLUMN_PATTERN.findall(instruction))
    claim: str = COLUMN_PATTERN.sub(
        lambda match: "" if match[1] in image_columns else match[1], instruction
    )
    system_prompt: str = (
        "You will be given some context, a question and a list of labels. "
        f"Labels: {json.dumps(labels)}. "
        'Return only a JSON object {"label": ...} holding one label from the list, '
        f'or "{NO_LABEL}" if no label fits.'
    )

    def classify_row(row: dict[Hashable, Any]) -> str | None:
        """Send one request for one row and return the matched label."""
        messages: list[Message] = build_messages(
            row, columns, claim, system_prompt, image_columns=image_columns
        )
        answer: dict[str, Any] = complete_json(client, messages, ["label"])
        return match_label(answer["label"], labels)

    # The proxy allows 20 concurrent requests; map() returns results in row order.
    with ThreadPoolExecutor(max_workers=20) as executor:
        predicted_labels: list[str | None] = list(
            executor.map(classify_row, df.to_dict(orient="records"))
        )

    # dtype=object keeps None; a plain list would turn it into NaN.
    label_column: pd.Series = pd.Series(predicted_labels, index=df.index, dtype=object)
    return df.assign(**{output_column: label_column})
