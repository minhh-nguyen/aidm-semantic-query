import json
from typing import Any

import pandas as pd

from aidm_semantic_query.llm.client import LLMClient, Message
from aidm_semantic_query.sem_ops.common import (
    build_messages,
    parse_columns,
)


def sem_map(
    df: pd.DataFrame,
    instruction: str,
    client: LLMClient,
    output_columns: dict[str, str],  # {name_output_col: column description}
) -> pd.DataFrame:
    """Return a copy of ``df`` with ``instruction`` applied to each row.
    The answer for each row is stored in ``output_column``.
    """
    columns: list[str] = parse_columns(instruction, df)
    map_command: str = instruction.format(**{column: column for column in columns})

    system_prompt: str = (
        "You will be given some context and a map command. "
        "Apply the map command to the given context. "
        f"Return a JSON object with keys correspond to {output_columns} "
        "Do not add explanations."
    )

    answers: list[str] = []
    for row in df.to_dict(orient="records"):
        messages: list[Message] = build_messages(
            row, columns, map_command, system_prompt
        )
        answers.append(client.complete(messages).strip())

    results: list[dict[str, Any]] = []
    for a in answers:
        results.append(json.loads(a))

    return pd.concat([df.reset_index(drop=True), pd.DataFrame(results)], axis=1)
