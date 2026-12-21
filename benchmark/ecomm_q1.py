"""Run SemBench Ecomm Q1 with the basic engine (demo on a small stratified sample).
There are too many rows in this table, if 1 call API per row => cost too much => sample with 13 negative rows + (ground truth = 7 rows)
BigQuery original (SemBench/files/ecomm/queries/dialects/bigquery/q1.sql):
    SELECT id FROM fashion_product_images.STYLES_DETAILS
    WHERE AI.IF(('The product is a backpack from Reebok: ',
        styles_details.productDisplayName, ' ',
        styles_details.productDescriptors.description.value));
"""

from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
from aidm_semantic_query.benchmark import (
    QueryBenchmark,
    connect_with_tables,
    precision_recall,
)

from aidm_semantic_query.config import PROJECT_ROOT
from aidm_semantic_query.llm.client import LLMClient
from aidm_semantic_query.plan.node import Project, SemFilter, TableScan

STYLES_DETAILS_PARQUET: Path = (
    PROJECT_ROOT
    / "SemBench/files/ecomm/data/fashion_product_images/styles_details.parquet"
)
#: Only these columns are read: the whole table is ~20k characters per row.
NUM_NEGATIVES: int = 13
SEED: int = 0


def description_of(descriptors: dict[str, Any] | None) -> str:
    """Return ``descriptors["description"]["value"]``, or "" when it is missing."""
    if not descriptors or not descriptors.get("description"):
        return ""
    return descriptors["description"].get("value") or ""


def gold_mask(products: pd.DataFrame) -> pd.Series:
    """Rows selected by q1's ground truth (used only for scoring)."""
    return (products["brandName"] == "Reebok") & (
        products["articleType"].str.get("typeName") == "Backpacks"
    )


def stratified_sample(products: pd.DataFrame) -> pd.DataFrame:
    """All gold rows plus NUM_NEGATIVES random non-gold rows, shuffled.
    There are 7 correct rows (ground truth), model should return 7 rows also
    Because the table is too large so currently in dev phase I combine 7 correct with 13 random negative rows from the table
    """
    mask: pd.Series = gold_mask(products)
    # choose random 13 negative rows in the entire table (44.493 negative rows)
    negatives: pd.DataFrame = products[~mask].sample(n=NUM_NEGATIVES, random_state=SEED)  # pyright: ignore[reportAssignmentType]

    return pd.concat([products[mask], negatives]).sample(frac=1, random_state=SEED)  # pyright: ignore[reportReturnType]


def run_q1(products: pd.DataFrame, client: LLMClient) -> pd.DataFrame:
    """Plan: TableScan -> SemFilter -> Project(id)."""
    # Register only the columns the engine needs, with a plain-text description.
    table: pd.DataFrame = products[["id", "productDisplayName"]].assign(
        description=products["productDescriptors"].map(description_of)
    )
    connection: duckdb.DuckDBPyConnection = connect_with_tables({"styles": table})
    scan = TableScan(
        connection=connection,
        table="styles",
        columns=("id", "productDisplayName", "description"),
    )

    # Only text columns reach the model; brandName and articleType are the ground
    # truth, so they are used for scoring and never named in the instruction.
    filtered = SemFilter(
        instruction=(
            "The product is a backpack from Reebok. "
            "Name: {productDisplayName}. Description: {description}"
        ),
        child=scan,
        client=client,
    )
    projected = Project(columns=("id",), child=filtered)
    return pd.DataFrame(data=projected, columns=["id"])


def f1_score(precision: float, recall: float) -> float:
    total: float = precision + recall
    return 2 * precision * recall / total if total else 0.0


def evaluate(
    result: pd.DataFrame, products: pd.DataFrame
) -> tuple[float, float, float]:
    """Precision, recall and F1 of the returned ids against q1's ground truth."""
    gold_ids: set[int] = set(products.loc[gold_mask(products), "id"])
    returned_ids: set[int] = set(result["id"])
    precision, recall = precision_recall(returned_ids, gold_ids)
    return precision, recall, f1_score(precision, recall)


PARQUET_COLUMNS: list[str] = [
    "id",
    "brandName",
    "articleType",
    "productDisplayName",
    "productDescriptors",
]


class EcommQ1Benchmark(QueryBenchmark[pd.DataFrame, tuple[float, float, float]]):
    def load_data(self) -> pd.DataFrame:
        return stratified_sample(
            pd.read_parquet(STYLES_DETAILS_PARQUET, columns=PARQUET_COLUMNS)
        )

    def run_plan(self, data: pd.DataFrame, client: LLMClient) -> pd.DataFrame:
        return run_q1(data, client)

    def evaluate(
        self, result: pd.DataFrame, data: pd.DataFrame
    ) -> tuple[float, float, float]:
        return evaluate(result, data)

    def format_metrics(self, metrics: tuple[float, float, float]) -> str:
        precision, recall, f1 = metrics
        return (
            f"sample: gold rows + {NUM_NEGATIVES} random negatives (seed {SEED})\n"
            f"precision={precision:.2f} recall={recall:.2f} f1={f1:.2f}"
        )


def main() -> None:
    EcommQ1Benchmark().run()


if __name__ == "__main__":
    main()
