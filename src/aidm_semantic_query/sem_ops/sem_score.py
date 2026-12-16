import pandas as pd

from aidm_semantic_query.llm.client import LLMClient


def sem_score(
    df: pd.DataFrame,
    instruction: str,
    client: LLMClient,
) -> pd.DataFrame: ...


# TODO
