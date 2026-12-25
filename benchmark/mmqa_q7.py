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
from aidm_semantic_query.plan.node import Join, Project, SemFilter, TableScan
from aidm_semantic_query.sem_ops.common import IMAGE_SUFFIXES

DATA: Path = PROJECT_ROOT / "SemBench/files/mmqa/data/sf_100"
TAMPA_AIRPORT: Path = DATA / "tampa_international_airport.csv"
GROUND_TRUTH: Path = PROJECT_ROOT / "SemBench/files/mmqa/query/natural_language/q7.json"


def run_q7(data: pd.DataFrame, client: LLMClient) -> pd.DataFrame:
    """Plan: SemFilter(Europe) -> DISTINCT airlines -> Join(classify each image).

    The SQL file has no Europe condition, but the question in q7.json and the
    other SemBench runners do. It also removes rows before the expensive join.
    """
    connection: duckdb.DuckDBPyConnection = duckdb.connect()
    connection.register("airport", data)

    images: pd.DataFrame = pd.DataFrame(
        {
            "uri": [
                str(path)
                for path in sorted((DATA / "images").iterdir())
                if path.suffix.lower() in IMAGE_SUFFIXES
            ]
        }
    )
    connection.register("images", images)

    # Text-only filter, one call per row.
    in_europe = SemFilter(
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
    europe: pd.DataFrame = pd.DataFrame(data=in_europe, columns=["Airlines"])
    connection.register("europe", europe)
    connection.execute(
        "CREATE VIEW european_airlines AS SELECT DISTINCT Airlines FROM europe"
    )

    # One call per image instead of one call per (airline, image) pair. This assumes
    # an image shows the logo of at most one airline, which holds for the q7 gold.
    joined: Join = Join(
        # "none" is the default: asking which airline a logo belongs to made the model
        # label images that are no logo at all.
        instruction=(
            "Most images are not logos of any listed airline. Answer a label only if "
            "the image clearly shows that airline's name or emblem, otherwise none. "
            "{uri:image}"
        ),
        classified_child=TableScan(
            connection=connection, table="images", columns=("uri",)
        ),
        label_child=TableScan(
            connection=connection,
            table="european_airlines",
            columns=("Airlines",),
        ),
        label_column="Airlines",
        client=client,
    )
    projected: Project = Project(columns=("Airlines", "uri"), child=joined)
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
    # Prints only the client stats, without the time, as the script always did.
    show_time = False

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
