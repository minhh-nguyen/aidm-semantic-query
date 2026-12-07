"""Plan nodes: each one pulls rows from its child and yields rows to its parent.

Movie Q1 as a plan: TableScan -> SemFilter -> Project -> Limit.
Rows are pulled on demand, so Limit stops SemFilter from sending more requests.

Volcano model: Scan -> Filter -> Project -> Limit
"""

import itertools
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol

import duckdb
import pandas as pd

from aidm_semantic_query.llm.client import LLMClient
from aidm_semantic_query.sem_ops.sem_filter import sem_filter

Row = dict[str, Any]


class Node(Protocol):
    """Anything that yields rows; this is what makes nodes composable."""

    def __iter__(self) -> Iterator[Row]: ...


@dataclass
class TableScan:
    """Read the given columns of a DuckDB table."""

    connection: duckdb.DuckDBPyConnection
    table: str
    columns: tuple[str, ...]

    def __iter__(self) -> Iterator[Row]:
        column_list: str = ", ".join(f'"{column}"' for column in self.columns)
        query: str = f'SELECT {column_list} FROM "{self.table}"'
        # fetchall() finishes the query, so other nodes can use the connection.
        for values in self.connection.execute(query).fetchall():
            yield dict(zip(self.columns, values, strict=True))


@dataclass
class SemFilter:
    """Keep the rows for which the instruction holds, e.g. "Positive? {reviewText}"."""

    instruction: str
    child: Node
    client: LLMClient
    batch_size: int = 20

    def __iter__(self) -> Iterator[Row]:
        for batch in itertools.batched(self.child, self.batch_size):
            kept: pd.DataFrame = sem_filter(
                pd.DataFrame(list(batch)), self.instruction, self.client
            )
            # The index of a kept row is its position in the batch. Yielding the
            # original row avoids pandas type changes such as int -> float.
            for position in kept.index:
                yield batch[position]


@dataclass
class Project:
    """Keep only the given columns."""

    columns: tuple[str, ...]
    child: Node

    def __iter__(self) -> Iterator[Row]:
        for row in self.child:
            yield {column: row[column] for column in self.columns}


@dataclass
class Limit:
    """Yield at most ``num_rows`` rows."""

    num_rows: int
    child: Node

    def __iter__(self) -> Iterator[Row]:
        yield from itertools.islice(self.child, self.num_rows)
