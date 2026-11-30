"""Semantic map: transform each record by applying a natural language mapping.

Given a mapping function and a set of records, produce a new set of records
where each value has been transformed according to the mapping. The mapping
is expressed in natural language (e.g., "replace 'bad' with 'good'").
"""

from typing import Any

from aidm_semantic_query.llm.client import LLMClient
from aidm_semantic_query.types import LMOutput


def sem_map(
    records: list[Any],
    model: LLMClient,
    mapping: str,
) -> list[dict[str, Any]]:
    """Map each record using a natural language transformation.

    For each record, the LLM is asked to apply the mapping to the record's
    values and return the transformed record. Returns a list of dictionaries
    (one per input row).
    """
    if not records:
        return []

    # Build a prompt that asks the LLM to transform each record according to the mapping.
    prompt = f"Mapping: {mapping}\nRows:\n"
    for i, row in enumerate(records):
        prompt += f"{i}: {row}\n"
    prompt += "For each row, return the transformed record as a JSON object."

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
