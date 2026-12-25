"""Plan nodes: each one pulls rows from its child and yields rows to its parent.

Movie Q1 as a plan: TableScan -> SemFilter -> Project -> Limit.
Rows are pulled on demand, so Limit stops SemFilter from sending more requests.

Volcano model: Scan -> Filter -> Project -> Limit
"""

import itertools
from collections import Counter, defaultdict, deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import duckdb
import pandas as pd

from aidm_semantic_query.llm.client import LLMClient
from aidm_semantic_query.sem_ops.sem_classify import sem_classify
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
    """Add the ``output_columns`` to every row, e.g. "Brand of {productDisplayName}?"."""

    instruction: str
    child: Node
    client: LLMClient
    output_columns: dict[str, str]  # new column name: describe column

    def __iter__(self) -> Iterator[Row]:
        def map_row(row: Row) -> Row:
            """Send one request for one row and return the row with its new columns."""
            mapped: pd.DataFrame = sem_map(
                pd.DataFrame([row]), self.instruction, self.client, self.output_columns
            )
            return mapped.to_dict(orient="records")[0]

        # Same sliding window as SemFilter: rows come out in input order, and a
        # Limit above stops the scan instead of paying for every row.
        window: int = 20
        with ThreadPoolExecutor(max_workers=window) as executor:
            pending: deque[Future[Row]] = deque()
            for row in self.child:
                pending.append(executor.submit(map_row, row))
                if len(pending) == window:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()


@dataclass
class Join:
    instruction: str  # e.g., "Which racetrack? {uri:image}"
    classified_child: Node
    label_child: Node
    label_column: str  # e.g., "Track"
    client: LLMClient

    def __iter__(self) -> Iterator[Row]:
        label_rows: list[Row] = list(self.label_child)
        image_rows: list[Row] = list(self.classified_child)

        if not label_rows or not image_rows:
            return  # nothing can match, so spend no request

        # Build side: one pass over label_rows, grouped by label.
        rows_by_label: dict[str, list[Row]] = defaultdict(list)
        for label_row in label_rows:
            rows_by_label[label_row[self.label_column]].append(label_row)

        labels: list[str] = list(rows_by_label)  #  distinct labels, in first-seen order

        df: pd.DataFrame = pd.DataFrame(image_rows)
        classified_df: pd.DataFrame = sem_classify(
            df, self.instruction, labels, self.client
        )
        for row in classified_df.to_dict(orient="records"):
            for label_row in rows_by_label.get(row["label"], []):
                yield {**row, **label_row}


@dataclass
class SemJoin:
    """Yield {**l, **r} for every pair (l, r) that satisfies `condition`."""

    left_node: Node  # bảng L (một nhánh của plan)
    right_node: Node  # bảng R
    condition: str  # "Photo {uri:image} was taken at {Track}"
    client: LLMClient
    strategy: Literal["auto", "nested", "classify", "embedding"] = "auto"

    def __iter__(self) -> Iterator[Row]:
        if self.strategy not in ("auto", "nested"):
            raise NotImplementedError(
                f"strategy {self.strategy!r} is not implemented yet"
            )

        # Blocking node: materialise each side once, so a sub-plan runs a single time.
        left_rows: list[Row] = list(self.left_node)
        right_rows: list[Row] = list(self.right_node)
        if not left_rows or not right_rows:
            return  # nothing can match, so spend no request

        # {**l, **r} would silently overwrite a shared column, so fail loudly instead.
        shared: set[str] = set(left_rows[0]) & set(right_rows[0])
        if shared:
            raise ValueError(f"column names exist in both tables: {sorted(shared)}")

        def keeps(pair: Row) -> bool:
            """Send one request for one (left, right) pair."""
            kept: pd.DataFrame = sem_filter(
                pd.DataFrame([pair]), self.condition, self.client
            )
            return not kept.empty

        # Sliding window: up to `window` requests in flight, pairs yielded in input order.
        window: int = 20
        with ThreadPoolExecutor(max_workers=window) as executor:
            pending: deque[tuple[Row, Future[bool]]] = deque()
            for left_row in left_rows:
                for right_row in right_rows:
                    pair: Row = {**left_row, **right_row}
                    pending.append((pair, executor.submit(keeps, pair)))
                    if len(pending) == window:
                        head_pair, head_verdict = pending.popleft()
                        if head_verdict.result():
                            yield head_pair

            while pending:
                head_pair, head_verdict = pending.popleft()
                if head_verdict.result():
                    yield head_pair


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
