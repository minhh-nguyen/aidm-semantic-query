"""Semantic score: classify each record as positive or negative.

Given a set of records, the LLM is asked to score whether each record
matches a given criterion. Returns a list of booleans (one per row).
"""

from typing import Any

from aidm_semantic_query.llm.client import LLMClient
from aidm_semantic_query.types import LMOutput


def sem_score(
    records: list[Any],
    model: LLMClient,
    criterion: str,
) -> list[bool]:
    """Score each record against a natural language criterion.

    For each record, the LLM is asked whether it satisfies the criterion.
    Returns a list of booleans (one per input row).
    """
    if not records:
        return []

    prompt = f"Criterion: {criterion}\nRows:\n"
    for i, row in enumerate(records):
        prompt += f"{i}: {row}\n"
    prompt += "For each row, output True or False indicating whether the record satisfies the criterion."

    outputs = model([{"role": "system", "content": prompt}])
    verdicts = _parse_booleans(outputs.outputs)
    return verdicts


def _parse_booleans(outputs: list[str]) -> list[bool]:
    """Parse boolean values from LLM output strings."""
    results = []
    for output in outputs:
        if "True" in output:
            results.append(True)
        elif "False" in output:
            results.append(False)
        else:
            results.append(False)
    return results
