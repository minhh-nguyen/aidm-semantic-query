import pandas as pd

from aidm_semantic_query.llm.client import LLMClient
from aidm_semantic_query.sem_ops.sem_filter import COLUMN_PATTERN, sem_filter


# basic implementation using cross join
def sem_join(
    left_df: pd.DataFrame, right_df: pd.DataFrame, condition: str, client: LLMClient
) -> pd.DataFrame:
    """Return every pair of rows (left, right) for which ``condition`` holds."""
    shared: set[str] = set(left_df.columns) & set(right_df.columns)
    if shared:
        raise ValueError(f"column names exist in both tables: {sorted(shared)}")
    # Deduplicate columns, extract only necessary columns from left and right tables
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
    matched: pd.DataFrame = sem_filter(unique_pairs, condition, client)

    return left_df.merge(matched, on=left_cols).merge(right_df, on=right_cols)
