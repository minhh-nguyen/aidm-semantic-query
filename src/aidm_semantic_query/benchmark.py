"""Base class for the SemBench query scripts: one fixed run order, per-query steps.

Every script under ``benchmark/`` does the same thing: load data, run a plan on a
DuckDB connection, score the result against the gold answer, time the plan and
print the numbers. ``QueryBenchmark.run()`` owns that order (template method),
a subclass only supplies the query-specific steps.
"""

import time
from abc import ABC, abstractmethod
from collections.abc import Collection, Mapping

import duckdb
import pandas as pd

from aidm_semantic_query.config import Config, load_config, setup_logging
from aidm_semantic_query.llm.client import LLMClient


def relative_error(predicted: int, gold: int) -> float:
    """SemBench's relative error for counts: |predicted - gold| / |gold|."""
    if gold != 0:
        return abs(predicted - gold) / abs(gold)
    return float("inf") if predicted != 0 else 0.0


def precision_recall[T](
    returned: Collection[T], gold: Collection[T]
) -> tuple[float, float]:
    """Precision and recall of two sets; an empty side scores 0.0, not a division error."""
    returned_set: set[T] = set(returned)
    gold_set: set[T] = set(gold)
    correct: int = len(returned_set & gold_set)
    precision: float = correct / len(returned_set) if returned_set else 0.0
    recall: float = correct / len(gold_set) if gold_set else 0.0
    return precision, recall


def connect_with_tables(
    tables: Mapping[str, pd.DataFrame],
) -> duckdb.DuckDBPyConnection:
    """Open an in-memory DuckDB connection with each DataFrame registered under its name."""
    connection: duckdb.DuckDBPyConnection = duckdb.connect()
    for name, frame in tables.items():
        connection.register(name, frame)
    return connection


class QueryBenchmark[Data, Metrics](ABC):
    """Template for one benchmark query.

    ``Data`` is what ``load_data`` returns (usually the gold-carrying DataFrame)
    and ``Metrics`` is what ``evaluate`` returns (a tuple of scores).
    """

    #: Print the plan's result DataFrame before the metrics.
    show_result: bool = True
    #: Print ``time=...s`` in front of the client stats; some scripts only print the stats.
    show_time: bool = True

    @abstractmethod
    def load_data(self) -> Data:
        """Read the input data; this is not part of the timed section."""

    @abstractmethod
    def run_plan(self, data: Data, client: LLMClient) -> pd.DataFrame:
        """Build and execute the query plan; this is the timed section."""

    @abstractmethod
    def evaluate(self, result: pd.DataFrame, data: Data) -> Metrics:
        """Score the result against the gold answer (labels are never sent to the model)."""

    @abstractmethod
    def format_metrics(self, metrics: Metrics) -> str:
        """Render the metrics as the single line the script prints."""

    def make_client(self, config: Config) -> LLMClient:
        """Return the client the plan uses; override to use a fake that spends no budget."""
        return LLMClient(config)

    def run(self) -> None:
        """Run the whole benchmark: config, client, data, timed plan, score, report."""
        config: Config = load_config()
        setup_logging(config)
        client: LLMClient = self.make_client(config)
        data: Data = self.load_data()

        # perf_counter is monotonic, so a clock change cannot give a negative time.
        start: float = time.perf_counter()
        result: pd.DataFrame = self.run_plan(data, client)
        elapsed_s: float = time.perf_counter() - start

        metrics: Metrics = self.evaluate(result, data)
        self.report(result, metrics, elapsed_s, client)

    def report(
        self,
        result: pd.DataFrame,
        metrics: Metrics,
        elapsed_s: float,
        client: LLMClient,
    ) -> None:
        """Print result, metrics and cost; override to change the order or add lines."""
        if self.show_result:
            print(result)
        print(self.format_metrics(metrics))
        self.print_footer(elapsed_s, client)

    def print_footer(self, elapsed_s: float, client: LLMClient) -> None:
        """Print the elapsed time and the client's usage stats."""
        if self.show_time:
            print(f"time={elapsed_s:.1f}s {client.stats}")
        else:
            print(client.stats)
