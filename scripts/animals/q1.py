# File: files/animals/query/bigquery/Q1.sql
# -- Q1: How many pictures of zebras do we have in our database?
# -- Ground truth: select count(*) from ImageData where Species LIKE '%ZEBRA%';
# SELECT COUNT(*) AS count
# FROM animals_dataset.image_data_mm
# WHERE AI.IF(('Does this image contain a zebra?', image));

import time
from pathlib import Path

import duckdb
import pandas as pd

from aidm_semantic_query.config import PROJECT_ROOT, Config, load_config, setup_logging
from aidm_semantic_query.llm.client import LLMClient
from aidm_semantic_query.plan.node import Count, SemFilter, TableScan
from aidm_semantic_query.sem_ops.common import IMAGE_COLUMN_PATTERN, check_image_columns

image_data_path: Path = (
    PROJECT_ROOT / "SemBench/files/animals/data/sf_200/image_data.csv"
)


def run_q1(images_df: pd.DataFrame, client: LLMClient) -> pd.DataFrame:
    connection: duckdb.DuckDBPyConnection = duckdb.connect()
    connection.register("images", images_df)

    image_columns: frozenset[str] = frozenset(
        IMAGE_COLUMN_PATTERN.findall(
            "Does this image contain a zebra? {ImagePath:image}"
        )
    )
    check_image_columns(
        images_df, image_columns
    )  # validate entire column before send to LLM
    scan = TableScan(
        connection=connection,
        table="images",
        columns=("ImagePath",),
    )

    filtered = SemFilter(
        instruction=("Does this image contain a zebra? {ImagePath:image}"),
        child=scan,
        client=client,
    )
    count = Count(child=filtered, output_column="count")
    return pd.DataFrame(data=count, columns=["count"])


def relative_error(predicted: int, gold: int) -> float:
    """SemBench's relative error for counts: |predicted - gold| / |gold|."""
    if gold != 0:
        return abs(predicted - gold) / abs(gold)
    return float("inf") if predicted != 0 else 0.0


def evaluate(result: pd.DataFrame, images_df: pd.DataFrame) -> tuple[int, int, float]:
    """Return the predicted zebra count, the gold count and the relative error."""
    # Gold is the SQL "Species LIKE '%ZEBRA%'", computed on the labels, never sent to the model.
    predicted: int = int(result["count"].iloc[0])
    gold: int = int(images_df["Species"].str.contains("ZEBRA", na=False).sum())
    return predicted, gold, relative_error(predicted, gold)


def main() -> None:
    config: Config = load_config()
    setup_logging(config)
    client: LLMClient = LLMClient(config)
    images_df: pd.DataFrame = pd.read_csv(image_data_path)

    start: float = time.perf_counter()
    result: pd.DataFrame = run_q1(images_df, client)
    elapsed_s: float = time.perf_counter() - start

    predicted, gold, error = evaluate(result, images_df)
    print(result)
    print(f"predicted={predicted} gold={gold} relative_error={error:.2f}")
    print(f"time={elapsed_s:.1f}s {client.stats}")


if __name__ == "__main__":
    main()
