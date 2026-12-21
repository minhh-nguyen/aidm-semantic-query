"""Run SemBench Movie Q3 with the basic engine: count the positive reviews of taken_3.

Plan: TableScan(where id = 'taken_3') -> SemFilter -> Count.
The relational filter runs in DuckDB first, so only taken_3 reviews cost LLM requests.

BigQuery original (SemBench/files/movie/query/bigquery/Q3.sql):
    SELECT COUNT(*) AS positive_review_cnt
    FROM movie.reviews AS r
    WHERE r.id = 'taken_3' AND AI.IF(('Determine if the following movie review is
    clearly positive, review: ', r.reviewText));
"""

from pathlib import Path

import duckdb
import pandas as pd

from aidm_semantic_query.benchmark import (
    QueryBenchmark,
    connect_with_tables,
    relative_error,
)
from aidm_semantic_query.config import PROJECT_ROOT
from aidm_semantic_query.llm.client import LLMClient
from aidm_semantic_query.plan.node import Count, SemFilter, TableScan

REVIEWS_CSV: Path = PROJECT_ROOT / "SemBench/files/movie/data/sf_2000/Reviews.csv"
INSTRUCTION: str = (
    "Determine if the following movie review is clearly positive. Review: {reviewText}"
)


def run_q3(reviews: pd.DataFrame, client: LLMClient) -> pd.DataFrame:
    """Return one row with the number of clearly positive taken_3 reviews."""
    table_name = "reviews"
    connection: duckdb.DuckDBPyConnection = connect_with_tables({table_name: reviews})

    scan = TableScan(connection, table_name, ("reviewText",), where="id = 'taken_3'")
    filtered = SemFilter(instruction=INSTRUCTION, child=scan, client=client)
    count = Count(child=filtered, output_column="positive_review_cnt")
    return pd.DataFrame(data=count, columns=["positive_review_cnt"])


def evaluate(result: pd.DataFrame, reviews: pd.DataFrame) -> tuple[int, int, float]:
    """Return the predicted count, the gold count and the relative error."""
    # The label scoreSentiment is used only here, never sent to the model.
    predicted: int = int(result["positive_review_cnt"].iloc[0])
    gold: int = len(
        reviews.loc[
            (reviews["id"] == "taken_3") & (reviews["scoreSentiment"] == "POSITIVE")
        ]
    )
    return predicted, gold, relative_error(predicted, gold)


class MovieQ3Benchmark(QueryBenchmark[pd.DataFrame, tuple[int, int, float]]):
    def load_data(self) -> pd.DataFrame:
        # All rows are loaded into DuckDB; only the taken_3 rows reach the LLM.
        return pd.read_csv(REVIEWS_CSV)

    def run_plan(self, data: pd.DataFrame, client: LLMClient) -> pd.DataFrame:
        return run_q3(data, client)

    def evaluate(
        self, result: pd.DataFrame, data: pd.DataFrame
    ) -> tuple[int, int, float]:
        return evaluate(result, data)

    def format_metrics(self, metrics: tuple[int, int, float]) -> str:
        predicted, gold, error = metrics
        return f"predicted={predicted} gold={gold} relative_error={error:.2f}"


def main() -> None:
    MovieQ3Benchmark().run()


if __name__ == "__main__":
    main()
