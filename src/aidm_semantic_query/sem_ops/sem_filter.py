"""Semantic filter: apply a natural language predicate to each record.

Given a predicate and a set of records, determine whether the predicate is
true for each record. Returns a list of booleans (one per row) indicating pass/fail.
"""

from typing import Any

from aidm_semantic_query.llm.client import LLMClient
from aidm_semantic_query.types import LMOutput


def sem_filter(
    records: list[Any],
    model: LLMClient,
    predicate: str,
    column: str | None = None,
) -> list[bool]:
    """Filter over records using a semantic predicate.

    For each record, the LLM is asked whether the predicate holds for that
    record. The result is a list of booleans (one per input row).
    """
    if not records:
        return []

    # Build a prompt that asks the LLM to evaluate each record against the predicate.
    prompt = f"Predicate: {predicate}\nRows:\n"
    for i, row in enumerate(records):
        prompt += f"{i}: {row}\n"
    prompt += "For each row, output True or False indicating whether the predicate is true for that row."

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
