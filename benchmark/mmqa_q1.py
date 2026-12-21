# File: files/mmqa/query/bigquery/q1.sql
# SQL
# WITH movie_with_director AS (
#   SELECT t.title, AI.GENERATE(
#       prompt => ("Extract the director name from the following movie
#       description: ", t.text)
#   ).result AS director
#   FROM mmqa.ben_piazza_text_data t
# )
# SELECT t2.director
#     FROM mmqa.ben_piazza t1
# JOIN movie_with_director t2
# ON t1.Title = t2.title
# WHERE t1.Role = "Bob Whitewood";

import json
from pathlib import Path

import duckdb
import pandas as pd

from aidm_semantic_query.benchmark import QueryBenchmark, precision_recall
from aidm_semantic_query.config import PROJECT_ROOT
from aidm_semantic_query.llm.client import LLMClient
from aidm_semantic_query.plan.node import Project, SemMap, TableScan


def normalize(name: str) -> str:
    """Same normalisation as SemBench: strip spaces and quotes, lower-case."""
    return name.strip(' "').lower()

DATA = Path(PROJECT_ROOT / "SemBench/files/mmqa/data/sf_100")
BEN_PIAZZA_DATA = DATA / "ben_piazza.csv"
BEN_PIAZZA_TEXT_DATA = DATA / "ben_piazza_text_data.csv"
GROUND_TRUTH = PROJECT_ROOT / "SemBench/files/mmqa/query/natural_language/q1.json"


def run_q1(data: pd.DataFrame, client: LLMClient) -> pd.DataFrame:
    """Plan: TableScan -> SemMap -> Project(id, category)."""
    connection: duckdb.DuckDBPyConnection = duckdb.connect()
    roles = pd.read_csv(BEN_PIAZZA_DATA)
    connection.register("roles", roles)  # ben_piazza.csv

    table_name = "texts"
    connection.register(table_name, data)  # ben_piazza_text_data.csv
    connection.execute(
        """
        CREATE VIEW whitewood AS
        SELECT t.title, t.text
        FROM roles r
        JOIN texts t ON r.Title = t.title
        WHERE r.Role = 'Bob Whitewood'
        """
    )

    scan = TableScan(
        connection=connection,
        table="whitewood",
        columns=("title", "text"),
    )

    # Only {text} columns reach the model
    map_instruction: str = (
        "Extract the director name from the following movie description: {text}"
    )
    mapped = SemMap(
        instruction=map_instruction,
        child=scan,
        client=client,
        output_columns={"director": "name of the director"},
    )
    projected = Project(columns=("director",), child=mapped)
    return pd.DataFrame(data=projected, columns=["director"])


def evaluate(result: pd.DataFrame) -> tuple[float, float]:
    """Precision and recall of the returned directors against SemBench's answer."""
    gold_names: list[str] = json.loads(GROUND_TRUTH.read_text())["ground_truth"]
    gold: set[str] = {normalize(name) for name in gold_names}
    # dropna: a director is None when the model never returned usable JSON.
    returned: set[str] = {normalize(name) for name in result["director"].dropna()}
    return precision_recall(returned, gold)


class MmqaQ1Benchmark(QueryBenchmark[pd.DataFrame, tuple[float, float]]):
    # This script has always printed only the client stats, without the time.
    show_time = False

    def load_data(self) -> pd.DataFrame:
        return pd.read_csv(BEN_PIAZZA_TEXT_DATA)

    def run_plan(self, data: pd.DataFrame, client: LLMClient) -> pd.DataFrame:
        return run_q1(data, client)

    def evaluate(
        self, result: pd.DataFrame, data: pd.DataFrame
    ) -> tuple[float, float]:
        # The gold answer comes from the JSON file, not from the input data.
        return evaluate(result)

    def format_metrics(self, metrics: tuple[float, float]) -> str:
        precision, recall = metrics
        return f"precision={precision:.2f} recall={recall:.2f}"


def main() -> None:
    MmqaQ1Benchmark().run()


if __name__ == "__main__":
    main()
