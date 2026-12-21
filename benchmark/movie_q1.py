"""Run SemBench Movie Q1 with the basic engine: five clearly positive reviews.

BigQuery original (SemBench/files/movie/query/bigquery/Q1.sql):
    SELECT reviewId FROM movie.reviews AS r
    WHERE AI.IF(('Determine if the following movie review is clearly positive, review: ', r.reviewText))
    LIMIT 5;
"""

from pathlib import Path

import duckdb
import pandas as pd

from aidm_semantic_query.benchmark import QueryBenchmark, connect_with_tables
from aidm_semantic_query.config import PROJECT_ROOT
from aidm_semantic_query.llm.client import LLMClient
from aidm_semantic_query.plan.node import Limit, Project, SemFilter, TableScan

REVIEWS_CSV: Path = PROJECT_ROOT / "SemBench/files/movie/data/sf_2000/Reviews.csv"
#: Small sample while developing: one LLM request per row costs real budget.
SAMPLE_ROWS: int = 20
LIMIT: int = 5


def run_q1(reviews: pd.DataFrame, client: LLMClient) -> pd.DataFrame:
    """Semantic part in Python, relational part (projection + LIMIT) in DuckDB."""
    connection: duckdb.DuckDBPyConnection = connect_with_tables({"reviews": reviews})
    scan = TableScan(
        connection=connection, table="reviews", columns=("reviewId", "reviewText")
    )

    filter_instruction: str = (
        "Determine if the following movie review is clearly positive."
        + " Review: {reviewText}"
    )
    filtered = SemFilter(instruction=filter_instruction, child=scan, client=client)
    projected = Project(columns=("reviewId",), child=filtered)
    limited = Limit(num_rows=5, child=projected)

    return pd.DataFrame(data=limited, columns=["reviewId"])


def evaluate(result: pd.DataFrame, reviews: pd.DataFrame) -> tuple[float, float]:
    """Precision and recall as SemBench's movie evaluator computes them for Q1."""
    # SemBench SQL: SELECT reviewId FROM Reviews WHERE scoreSentiment = 'POSITIVE'.
    # The label is used only here, never sent to the model.
    gold_ids: set[int] = set(
        reviews.loc[reviews["scoreSentiment"] == "POSITIVE", "reviewId"]
    )
    returned_ids: set[int] = set(result["reviewId"])
    correct: int = len(returned_ids & gold_ids)
    precision: float = correct / len(returned_ids) if returned_ids else 0.0
    recall: float = min(correct, LIMIT) / min(LIMIT, len(gold_ids)) if gold_ids else 0.0
    return precision, recall


class MovieQ1Benchmark(QueryBenchmark[pd.DataFrame, tuple[float, float]]):
    def load_data(self) -> pd.DataFrame:
        return pd.read_csv(REVIEWS_CSV).head(SAMPLE_ROWS)

    def run_plan(self, data: pd.DataFrame, client: LLMClient) -> pd.DataFrame:
        return run_q1(data, client)

    def evaluate(
        self, result: pd.DataFrame, data: pd.DataFrame
    ) -> tuple[float, float]:
        return evaluate(result, data)

    def format_metrics(self, metrics: tuple[float, float]) -> str:
        precision, recall = metrics
        return f"precision={precision:.2f} recall={recall:.2f}"


def main() -> None:
    MovieQ1Benchmark().run()


if __name__ == "__main__":
    main()
