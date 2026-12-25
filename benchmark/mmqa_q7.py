# Match airlines to images of their logos.
# File: files/mmqa/query/bigquery/q7.sql
#
# SELECT t.Airlines, i.uri
# FROM mmqa.tampa_international_airport t, mmqa.images i
# WHERE AI.IF(
#   STRUCT(
#       "You will be provided with an airline name and an image. ",
#       "Determine if the image shows the logo of the airline. ",
#       "Airline: ", t.Airlines, ", Image: ", i.uri
#   )
# );

import json
from pathlib import Path

import duckdb
import pandas as pd

from aidm_semantic_query.benchmark import QueryBenchmark, precision_recall
from aidm_semantic_query.config import PROJECT_ROOT
from aidm_semantic_query.llm.client import LLMClient
from aidm_semantic_query.plan.node import Project, SemFilter, SemJoin, TableScan
from aidm_semantic_query.sem_ops.common import IMAGE_SUFFIXES

DATA: Path = PROJECT_ROOT / "SemBench/files/mmqa/data/sf_100"
TAMPA_AIRPORT: Path = DATA / "tampa_international_airport.csv"
GROUND_TRUTH: Path = PROJECT_ROOT / "SemBench/files/mmqa/query/natural_language/q7.json"


def run_q7(data: pd.DataFrame, client: LLMClient) -> pd.DataFrame:
    """Plan: SemFilter(Europe) -> DISTINCT airlines -> SemJoin.

    The SQL file has no Europe condition, but the question in q7.json and the
    other SemBench runners do. It also removes rows before the expensive join.
    """
    connection: duckdb.DuckDBPyConnection = duckdb.connect()
    connection.register("airport", data)

    images_df: pd.DataFrame = pd.DataFrame(
        {
            "uri": [
                str(path)
                for path in sorted((DATA / "images").iterdir())
                if path.suffix.lower() in IMAGE_SUFFIXES
            ]
        }
    )
    connection.register("images", images_df)

    # Text-only filter, one call per row.
    eu_airlines_filtered = SemFilter(
        instruction=(
            "Given destinations '{Destinations}' of {Airlines}, "
            "the airline has flights to Europe."
        ),
        child=TableScan(
            connection=connection,
            table="airport",
            columns=("Airlines", "Destinations"),
        ),
        client=client,
    )

    image_scan = TableScan(connection, table="images", columns=("uri",))
    sem_joined = SemJoin(
        left_node=eu_airlines_filtered,
        right_node=image_scan,
        condition=(
            "You will be provided with an airline name and an image. "
            "Determine if the image shows the logo of the airline. "
            "Airline: {Airlines}, Image: {uri:image}"
        ),
        client=client,
    )
    projected: Project = Project(columns=("Airlines", "uri"), child=sem_joined)
    return pd.DataFrame(data=projected, columns=["Airlines", "uri"])


def evaluate(result: pd.DataFrame) -> tuple[float, float]:
    """Compare (airline, image file name) pairs with the ground truth."""
    gold_rows: list[list[str]] = json.loads(GROUND_TRUTH.read_text())["ground_truth"]
    gold: set[tuple[str, str]] = {(airline, name) for airline, name in gold_rows}
    # The ground truth holds file names only, the result holds full paths.
    returned: set[tuple[str, str]] = {
        (airline, Path(uri).name)
        for airline, uri in zip(result["Airlines"], result["uri"], strict=True)
    }
    return precision_recall(returned, gold)


class MmqaQ7Benchmark(QueryBenchmark[pd.DataFrame, tuple[float, float]]):
    def load_data(self) -> pd.DataFrame:
        return pd.read_csv(TAMPA_AIRPORT)

    def run_plan(self, data: pd.DataFrame, client: LLMClient) -> pd.DataFrame:
        return run_q7(data, client)

    def evaluate(self, result: pd.DataFrame, data: pd.DataFrame) -> tuple[float, float]:
        return evaluate(result)

    def format_metrics(self, metrics: tuple[float, float]) -> str:
        precision, recall = metrics
        return f"precision={precision:.4f} recall={recall:.4f}"


def main() -> None:
    MmqaQ7Benchmark().run()


if __name__ == "__main__":
    main()
