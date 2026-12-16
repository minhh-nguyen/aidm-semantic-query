import pandas as pd

from aidm_semantic_query.llm.client import LLMClient


def sem_join(
    df: pd.DataFrame,
    instruction: str,
    client: LLMClient,
) -> pd.DataFrame: ...


# TODO
# Cross Join with SemFilter
# should try with small table |M|x|N| first
