"""Plan nodes: each one pulls rows from its child and yields rows to its parent.

Movie Q1 as a plan: TableScan -> SemFilter -> Project -> Limit.
Rows are pulled on demand, so Limit stops SemFilter from sending more requests.

Volcano model: Scan -> Filter -> Project -> Limit
"""

import itertools
from collections import Counter, deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol

import duckdb
import pandas as pd

from aidm_semantic_query.llm.client import LLMClient
from aidm_semantic_query.sem_ops.sem_filter import sem_filter
from aidm_semantic_query.sem_ops.sem_map import sem_map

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
    where: str = ""

    def __iter__(self) -> Iterator[Row]:
        column_list: str = ", ".join(f'"{column}"' for column in self.columns)
        where_clause: str = f"WHERE {self.where}" if self.where != "" else ""
        query: str = f'SELECT {column_list} FROM "{self.table}" {where_clause}'
        # fetchall() finishes the query, so other nodes can use the connection.
        for values in self.connection.execute(query).fetchall():
            yield dict(zip(self.columns, values, strict=True))


@dataclass
class SemFilter:
    """Keep the rows for which the instruction holds, e.g. "Positive? {reviewText}"."""

    instruction: str
    child: Node
    client: LLMClient

    def __iter__(self) -> Iterator[Row]:
        def keeps(row: Row) -> bool:
            kept: pd.DataFrame = sem_filter(
                pd.DataFrame([row]), self.instruction, self.client
            )
            return not kept.empty

        # Sliding window: keep up to WINDOW requests in flight and yield results in
        # input order. A batch barrier would wait for its slowest request.
        window: int = 20
        with ThreadPoolExecutor(max_workers=window) as executor:
            pending: deque[tuple[Row, Future[bool]]] = deque()
            for row in self.child:
                pending.append((row, executor.submit(keeps, row)))
                if len(pending) == window:
                    head_row, head_verdict = pending.popleft()
                    if head_verdict.result():
                        yield head_row
            while pending:
                head_row, head_verdict = pending.popleft()
                if head_verdict.result():
                    yield head_row


@dataclass
class SemMap:
    instruction: str
    child: Node
    client: LLMClient
    output_columns: dict[str, str]  # new column name: describe column

    def __iter__(self) -> Iterator[Row]:
        for row in self.child:
            kept: pd.DataFrame = sem_map(
                pd.DataFrame([row]), self.instruction, self.client, self.output_columns
            )
            if not kept.empty:
                yield kept.to_dict(orient="records")[0]


@dataclass
class Join:
    """TODO: implement semantic join, current: basic"""

    # instruction: str
    # left_child: Node
    # right_child: Node
    # key: str
    # join_type: JoinType
    # columns: tuple[str, ...]

    # def __iter__(self) -> Iterator[Row]:
    #     for left_row in self.left_child:
    #         for right_row in self.right_child:
    #             if left_row.key == right_row.key:
    #                 if self.join_type == JoinType.LEFT_JOIN.value:
    #                     row = left_row
    #                 elif self.join_type == JoinType.RIGHT_JOIN.value:
    #                     row = right_row

    #                 kept: pd.DataFrame = sem_filter(
    #                     pd.DataFrame([row]), self.instruction, self.client
    #                 )
    #                 if not kept.empty:
    #                     yield row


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


@dataclass
class Count:
    """Count the rows of the child and yield one row, like SQL ``COUNT(*)``."""

    child: Node
    output_column: str = "count"

    def __iter__(self) -> Iterator[Row]:
        total: int = sum(1 for _ in self.child)
        yield {self.output_column: total}


@dataclass
class GroupBy:
    """Group rows by ``group_columns`` and yield one row per group with its row count."""

    group_columns: tuple[str, ...]
    child: Node
    row_count_column: str = "row_count"

    def __iter__(self) -> Iterator[Row]:
        # Blocking operator: every child row must be read before the first group is known.
        row_count_per_group: Counter[tuple[Any, ...]] = Counter(
            tuple(row[column] for column in self.group_columns) for row in self.child
        )
        for group_values, row_count in row_count_per_group.items():
            group_row: Row = dict(zip(self.group_columns, group_values, strict=True))
            yield {**group_row, self.row_count_column: row_count}


@dataclass
class OrderBy:
    """Sort all rows of the child by the value of ``sort_column``."""

    sort_column: str
    child: Node
    descending: bool = False

    def __iter__(self) -> Iterator[Row]:
        # Blocking operator, and sorted() is stable: rows with equal values keep their order.
        yield from sorted(
            self.child,
            key=lambda row: row[self.sort_column],
            reverse=self.descending,
        )
