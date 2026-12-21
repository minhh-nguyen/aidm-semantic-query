"""Run SemBench Ecomm Q3 with the basic engine.
BigQuery original (SemBench/files/ecomm/queries/dialects/bigquery/q3.sql):
    SELECT
        id, AI.GENERATE(
        ('Extract the brand name from the following product description. Only return
        the brand name, nothing else: ',
        styles_details.productDisplayName, ' ',
        styles_details.productDescriptors.description.value)).result AS category
    FROM fashion_product_images.STYLES_DETAILS;
"""

import math
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
from aidm_semantic_query.benchmark import QueryBenchmark, connect_with_tables

from aidm_semantic_query.config import PROJECT_ROOT
from aidm_semantic_query.llm.client import LLMClient
from aidm_semantic_query.plan.node import Project, SemMap, TableScan

STYLES_DETAILS_PARQUET: Path = (
    PROJECT_ROOT
    / "SemBench/files/ecomm/data/fashion_product_images/styles_details.parquet"
)

SEED: int = 0


def description_of(descriptors: dict[str, Any] | None) -> str:
    """Return ``descriptors["description"]["value"]``, or "" when it is missing."""
    if not descriptors or not descriptors.get("description"):
        return ""
    return descriptors["description"].get("value") or ""


def run_q3(products: pd.DataFrame, client: LLMClient) -> pd.DataFrame:
    """Plan: TableScan -> SemMap -> Project(id, category)."""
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
    MAP_INS: str = (
        "Extract the brand name from the following product. "
        + "{productDisplayName}, {description}"
    )
    mapped = SemMap(
        instruction=MAP_INS,
        child=scan,
        client=client,
        output_columns={"category": "the brand name only"},
    )
    projected = Project(columns=("id", "category"), child=mapped)
    return pd.DataFrame(data=projected, columns=["id", "category"])


def adjusted_rand_index(truth: pd.Series, predicted: pd.Series) -> float:
    """Agreement of two groupings, corrected for chance; 1.0 means identical."""
    table: pd.DataFrame = pd.crosstab(truth.to_numpy(), predicted.to_numpy())
    cells: int = sum(math.comb(int(n), 2) for n in table.to_numpy().ravel())
    rows: int = sum(math.comb(int(n), 2) for n in table.sum(axis=1))
    cols: int = sum(math.comb(int(n), 2) for n in table.sum(axis=0))
    total: int = math.comb(len(truth), 2)
    expected: float = rows * cols / total if total else 0.0
    maximum: float = (rows + cols) / 2
    return (cells - expected) / (maximum - expected) if maximum != expected else 1.0


NUM_BRANDS: int = 5
ROWS_PER_BRAND: int = 4


def brand_sample(products: pd.DataFrame) -> pd.DataFrame:
    """ROWS_PER_BRAND random rows from each of the most frequent brands."""
    top: list[str] = (  # pyright: ignore[reportAssignmentType]
        products["brandName"].value_counts().head(NUM_BRANDS).index.tolist()
    )
    frequent: pd.DataFrame = products[products["brandName"].isin(top)]  # pyright: ignore[reportAssignmentType]
    return frequent.groupby("brandName").sample(n=ROWS_PER_BRAND, random_state=SEED)  # pyright: ignore[reportReturnType]


def evaluate(result: pd.DataFrame, products: pd.DataFrame) -> float:
    """Adjusted rand index of the predicted brands against brandName."""
    joined: pd.DataFrame = result.merge(products[["id", "brandName"]], on="id")
    return adjusted_rand_index(joined["brandName"], joined["category"])  # pyright: ignore[reportArgumentType]


#: Only these columns are read: the whole table is ~20k characters per row.
PARQUET_COLUMNS: list[str] = [
    "id",
    "brandName",
    "productDisplayName",
    "productDescriptors",
]


class EcommQ3Benchmark(QueryBenchmark[pd.DataFrame, float]):
    def load_data(self) -> pd.DataFrame:
        return brand_sample(
            pd.read_parquet(STYLES_DETAILS_PARQUET, columns=PARQUET_COLUMNS)
        )

    def run_plan(self, data: pd.DataFrame, client: LLMClient) -> pd.DataFrame:
        result: pd.DataFrame = run_q3(data, client)
        # Normalize the brand name inside the timed section, as the script always did.
        result["category"] = (
            result["category"].fillna("UNKNOWN").str.strip().str.upper()
        )
        return result

    def evaluate(self, result: pd.DataFrame, data: pd.DataFrame) -> float:
        return evaluate(result, data)

    def format_metrics(self, metrics: float) -> str:
        return f"sample: {NUM_BRANDS} brands x {ROWS_PER_BRAND} rows (seed {SEED})\nari={metrics:.2f}"

    def report(
        self,
        result: pd.DataFrame,
        metrics: float,
        elapsed_s: float,
        client: LLMClient,
    ) -> None:
        # This script prints the metrics before the result table.
        print(self.format_metrics(metrics))
        print(result)
        self.print_footer(elapsed_s, client)


def main() -> None:
    EcommQ3Benchmark().run()


if __name__ == "__main__":
    main()
