"""Semantic join: keep the pairs of rows for which a condition holds.

Two physical strategies answer the same condition:

- nested: one True/False request per (left, right) pair.
- classify: one request per image, which judges every candidate label on its own.
  An image can therefore match several labels, or none.

AUTO picks the strategy that needs fewer requests.
"""

import math
from collections.abc import Hashable
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from typing import Any

import pandas as pd

from aidm_semantic_query.llm.client import LLMClient, Message
from aidm_semantic_query.sem_ops.common import (
    COLUMN_PATTERN,
    IMAGE_COLUMN_PATTERN,
    build_messages,
    complete_json,
    parse_bool_answer,
)
from aidm_semantic_query.sem_ops.sem_filter import sem_filter


class JoinStrategy(Enum):
    AUTO = "auto"
    NESTED = "nested"
    CLASSIFY = "classify"
    EMBEDDING = "embedding"


#: Longer candidate lists are split over several requests per image.
#: A guess: measure where accuracy starts to drop.
LABELS_PER_CALL: int = 100


def _pick_strategy(
    distinct_label_count: int, distinct_item_count: int, *, can_classify: bool
) -> JoinStrategy:
    """Pick the strategy with fewer requests. Counts are of distinct values."""
    nested_calls: int = distinct_label_count * distinct_item_count
    classify_calls: int = distinct_item_count * math.ceil(
        distinct_label_count / LABELS_PER_CALL
    )
    if can_classify and classify_calls < nested_calls:
        return JoinStrategy.CLASSIFY
    return JoinStrategy.NESTED


def _classify_sides(
    left_cols: list[str], right_cols: list[str], image_columns: frozenset[str]
) -> tuple[str, list[str]] | None:
    """Return (label column, item columns), or None if classify cannot be used.

    One side must be a single text column (the labels) and the other side must
    hold the images (the items to classify).
    """
    for label_cols, item_cols in ((left_cols, right_cols), (right_cols, left_cols)):
        if (
            len(label_cols) == 1
            and label_cols[0] not in image_columns
            and image_columns & set(item_cols)
        ):
            return label_cols[0], item_cols
    return None


def _sem_join_classify(
    unique_pairs: pd.DataFrame,
    label_column: str,
    item_columns: list[str],
    condition: str,
    client: LLMClient,
) -> pd.DataFrame:
    """Return the rows of ``unique_pairs`` that match, asking once per item."""
    image_columns: frozenset[str] = frozenset(IMAGE_COLUMN_PATTERN.findall(condition))
    claim: str = COLUMN_PATTERN.sub(
        lambda match: "" if match[1] in image_columns else match[1], condition
    )
    # The model answers with JSON keys, which are always strings.
    label_by_name: dict[str, Any] = {
        str(label): label for label in unique_pairs[label_column].dropna().unique()
    }
    names: list[str] = list(label_by_name)
    items_df: pd.DataFrame = unique_pairs.loc[:, item_columns].drop_duplicates()
    items: list[dict[Hashable, Any]] = items_df.to_dict(orient="records")
    requests: list[tuple[dict[Hashable, Any], list[str]]] = [
        (item, names[start : start + LABELS_PER_CALL])
        for item in items
        for start in range(0, len(names), LABELS_PER_CALL)
    ]

    def match_items(
        request: tuple[dict[Hashable, Any], list[str]],
    ) -> list[tuple[Any, ...]]:
        """Send one request and return a key for every matching pair."""
        item, candidates = request
        system_prompt: str = (
            "You will be given some context, a claim and a list of candidate values "
            f"for {label_column}. For each candidate, decide on its own whether the "
            "claim is true. Return only a JSON object mapping every candidate to "
            f"true or false. Candidates: {candidates}"
        )
        messages: list[Message] = build_messages(
            item, item_columns, claim, system_prompt, image_columns=image_columns
        )
        answer: dict[str, Any] = complete_json(client, messages, candidates)
        item_key: tuple[Any, ...] = tuple(item[column] for column in item_columns)
        return [
            (label_by_name[name], *item_key)
            for name in candidates
            if parse_bool_answer(str(answer[name])) is True
        ]

    with ThreadPoolExecutor(max_workers=20) as executor:
        matched_keys: set[tuple[Any, ...]] = {
            key for keys in executor.map(match_items, requests) for key in keys
        }

    mask: list[bool] = [
        key in matched_keys
        for key in unique_pairs[[label_column, *item_columns]].itertuples(
            index=False, name=None
        )
    ]
    # Selecting rows (instead of building a new frame) keeps the column dtypes,
    # so the merge back onto the inputs also works when nothing matched.
    return unique_pairs.loc[mask]


def sem_join(
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    condition: str,
    client: LLMClient,
    strategy: JoinStrategy = JoinStrategy.AUTO,
) -> pd.DataFrame:
    """Return every pair of rows (left, right) for which ``condition`` holds."""
    strategy = JoinStrategy(strategy)  # also accepts "classify"; rejects typos
    if strategy == JoinStrategy.EMBEDDING:
        raise NotImplementedError("strategy 'embedding' is not implemented yet")
    shared: set[str] = set(left_df.columns) & set(right_df.columns)
    if shared:
        raise ValueError(f"column names exist in both tables: {sorted(shared)}")

    # Only the columns the condition reads decide the answer, so deduplicate on them.
    condition_cols: list[str] = list(dict.fromkeys(COLUMN_PATTERN.findall(condition)))
    left_cols: list[str] = [c for c in condition_cols if c in left_df.columns]
    right_cols: list[str] = [c for c in condition_cols if c in right_df.columns]

    unknown: list[str] = [
        c for c in condition_cols if c not in left_cols and c not in right_cols
    ]
    if unknown:
        raise ValueError(f"columns {unknown} are in neither table")
    if not left_cols or not right_cols:
        raise ValueError("condition must use a column from each table")

    unique_pairs: pd.DataFrame = (
        left_df[left_cols]
        .drop_duplicates()
        .merge(right_df[right_cols].drop_duplicates(), how="cross")
    )

    image_columns: frozenset[str] = frozenset(IMAGE_COLUMN_PATTERN.findall(condition))
    sides: tuple[str, list[str]] | None = _classify_sides(
        left_cols, right_cols, image_columns
    )
    if strategy == JoinStrategy.CLASSIFY and sides is None:
        raise ValueError(
            "classify needs one text column on one side and an image column on the other"
        )
    if strategy == JoinStrategy.AUTO and sides is not None:
        label_column, item_columns = sides
        strategy = _pick_strategy(
            len(set(unique_pairs[label_column].dropna())),
            len(unique_pairs[item_columns].drop_duplicates()),
            can_classify=True,
        )

    matched: pd.DataFrame
    if strategy == JoinStrategy.CLASSIFY and sides is not None:
        matched = _sem_join_classify(unique_pairs, *sides, condition, client)
    else:
        matched = sem_filter(unique_pairs, condition, client)

    return left_df.merge(matched, on=left_cols).merge(right_df, on=right_cols)
