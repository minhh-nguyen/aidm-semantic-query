"""Semantic join: combine two tables using a natural language join condition.

Given two tables (or one table and a set of records) and a join condition,
produce a joined result. The join condition is expressed in natural language
(e.g., "join on reviewId where the review text contains 'great'").
"""

from typing import Any

from aidm_semantic_query.llm.client import LLMClient
from aidm_semantic_query.types import LMOutput


def sem_join(
    left: list[Any],
    right: list[Any],
    model: LLMClient,
    join_condition: str,
) -> list[dict[str, Any]]:
    """Join two sets of records using a semantic join condition.

    For each pair of records that satisfies the join condition, produce a
    joined record. Returns a list of dictionaries (one per joined row).
    """
    if not left or not right:
        return []

    # Build a prompt that asks the LLM to perform the join.
    prompt = f"Join condition: {join_condition}\nLeft table:\n"
    for i, row in enumerate(left):
        prompt += f"{i}: {row}\n"
    prompt += f"Right table:\n"
    for j, row in enumerate(right):
        prompt += f"{j}: {row}\n"
    prompt += "For each matching pair, return the joined record as a JSON object."

    outputs = model([{"role": "system", "content": prompt}])
    results = _parse_records(outputs.outputs)
    return results


def _parse_records(outputs: list[str]) -> list[dict[str, Any]]:
    """Parse JSON objects from LLM output strings."""
    import json
    results = []
    for output in outputs:
        try:
            data = json.loads(output)
            if isinstance(data, dict):
                results.append(data)
        except (json.JSONDecodeError, TypeError):
            pass
    return results
