import itertools
from collections.abc import Iterator
from typing import Any, Protocol

from aidm_semantic_query.llm.client import LLMClient

Row = dict[str, Any]

# Q1: TableScan -> SemFilter -> Project -> Limit


class Node(Protocol):
    schema: tuple[str, ...]

    def __iter__(self) -> Iterator[Row]: ...


class TableScan(Node):
    table: str
    columns: tuple[str, ...]

    def __iter__(self) -> Iterator[Row]:
        # duckdb.execute("SELECT reviewId, reviewText FROM Reviews")
        # yield from load_rows(self.table, self.columns)
        ...


class SemFilter(Node):
    predicate: str
    column: str
    child: Node
    client: LLMClient
    batch_size: int = 20

    def __iter__(self) -> Iterator[Row]:
        batch: list[Row] = []
        for row in self.child:
            batch.append(row)
            if len(batch) >= self.batch_size:
                yield from self._apply(batch)
                batch.clear()

        if batch:
            yield from self._apply(batch)

    def _apply(self, batch: list[Row]) -> Iterator[Row]:
        verdict: list[Row] = self.client.filter(
            self.predicate, [row[self.column] for row in batch]
        )

        for row, keep in zip(batch, verdict):
            yield row


class Project(Node):
    columns: tuple[str, ...]
    child: Node

    def __iter__(self) -> Iterator[Row]:
        for row in self.child:
            yield {column_name: row[column_name] for column_name in self.columns}


class Limit(Node):
    num_rows: int
    child: Node

    def __iter__(self) -> Iterator[Row]:
        yield from itertools.islice(self.child, self.num_rows)
