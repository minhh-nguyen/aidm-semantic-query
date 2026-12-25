import pandas as pd

from aidm_semantic_query.llm.client import LLMClient
from aidm_semantic_query.sem_ops.sem_filter import sem_filter


# basic implementation using cross join
def sem_join(
    left_df: pd.DataFrame, right_df: pd.DataFrame, condition: str, client: LLMClient
) -> pd.DataFrame:
    """Return every pair of rows (left, right) for which ``condition`` holds."""
    shared: set[str] = set(left_df.columns) & set(right_df.columns)
    if shared:
        raise ValueError(f"column names exist in both tables: {sorted(shared)}")
    pairs: pd.DataFrame = left_df.merge(right_df, how="cross")
    return sem_filter(pairs, condition, client)
