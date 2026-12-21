# File: files/animals/query/bigquery/Q1.sql
# -- Q1: How many pictures of zebras do we have in our database?
# -- Ground truth: select count(*) from ImageData where Species LIKE '%ZEBRA%';
# SELECT COUNT(*) AS count
# FROM animals_dataset.image_data_mm
# WHERE AI.IF(('Does this image contain a zebra?', image));

from pathlib import Path
from typing import NamedTuple, cast

import duckdb
import pandas as pd

from aidm_semantic_query.benchmark import (
    QueryBenchmark,
    connect_with_tables,
    relative_error,
)
from aidm_semantic_query.config import PROJECT_ROOT
from aidm_semantic_query.llm.client import LLMClient
from aidm_semantic_query.plan.node import SemFilter, TableScan
from aidm_semantic_query.sem_ops.common import IMAGE_COLUMN_PATTERN, check_image_columns

MISMATCH_LOG: Path = PROJECT_ROOT / "logs" / "animals_q1_mismatches.csv"


def run_q1(images_df: pd.DataFrame, client: LLMClient) -> pd.DataFrame:
    """Return the rows the model kept, one row per image with its ImagePath."""
    # This is necessary because author uses fixed path in the dataset
    images_df["ImagePath"] = images_df["ImagePath"].str.replace(
        "/home/jiale/SemBench/files/animals/source_data/hypnotu/dsail-porini/versions/2",
        str(PROJECT_ROOT / "SemBench/files/animals/data/sf_200"),
        regex=False,
    )

    connection: duckdb.DuckDBPyConnection = connect_with_tables({"images": images_df})

    instruction: str = "Does this image contain a zebra? {ImagePath:image}"
    image_columns: frozenset[str] = frozenset(IMAGE_COLUMN_PATTERN.findall(instruction))
    check_image_columns(
        images_df, image_columns
    )  # validate entire column before send to LLM
    scan = TableScan(connection=connection, table="images", columns=("ImagePath",))

    filtered = SemFilter(instruction=instruction, child=scan, client=client)
    # Keep the kept rows, not just a count, so the mismatch log can name the images.
    return pd.DataFrame(data=filtered, columns=["ImagePath"])


def gold_mask(images_df: pd.DataFrame) -> pd.Series:
    """Gold is the SQL "Species LIKE '%ZEBRA%'", computed on the labels, never sent to the model."""
    return images_df["Species"].str.contains("ZEBRA", na=False)


def evaluate(kept: pd.DataFrame, images_df: pd.DataFrame) -> tuple[int, int, float]:
    """Return the predicted zebra count, the gold count and the relative error."""
    predicted: int = len(kept)
    gold: int = int(gold_mask(images_df).sum())
    return predicted, gold, relative_error(predicted, gold)


def write_mismatch_log(
    kept: pd.DataFrame, images_df: pd.DataFrame, path: Path = MISMATCH_LOG
) -> pd.DataFrame:
    """Write every image the model got wrong, with the error type, to a CSV in logs/."""
    image_paths: pd.Series = cast(pd.Series, images_df["ImagePath"])
    predicted: pd.Series = image_paths.isin(kept["ImagePath"])
    gold: pd.Series = gold_mask(images_df)
    mismatch: pd.Series = predicted != gold
    wrong: pd.DataFrame = images_df.loc[mismatch].assign(
        predicted=predicted[mismatch], gold=gold[mismatch]
    )
    wrong["error"] = wrong["predicted"].map(
        lambda is_predicted: "false_positive" if is_predicted else "false_negative"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    wrong[["ImagePath", "Species", "gold", "predicted", "error"]].to_csv(
        path, index=False
    )
    return wrong


IMAGE_DATA_CSV: Path = (
    PROJECT_ROOT / "SemBench/files/animals/data/sf_200/image_data.csv"
)


class AnimalsQ1Metrics(NamedTuple):
    predicted: int
    gold: int
    relative_error: float
    wrong: int


class AnimalsQ1Benchmark(QueryBenchmark[pd.DataFrame, AnimalsQ1Metrics]):
    """Count zebra pictures; the result rows are not printed, the mismatch log is."""

    show_result = False

    def load_data(self) -> pd.DataFrame:
        return pd.read_csv(IMAGE_DATA_CSV)

    def run_plan(self, data: pd.DataFrame, client: LLMClient) -> pd.DataFrame:
        return run_q1(data, client)

    def evaluate(self, result: pd.DataFrame, data: pd.DataFrame) -> AnimalsQ1Metrics:
        predicted, gold, error = evaluate(result, data)
        # The log is written here because it needs the same kept/gold comparison.
        wrong: pd.DataFrame = write_mismatch_log(result, data)
        return AnimalsQ1Metrics(predicted, gold, error, len(wrong))

    def format_metrics(self, metrics: AnimalsQ1Metrics) -> str:
        return (
            f"predicted={metrics.predicted} gold={metrics.gold} "
            f"relative_error={metrics.relative_error:.2f}\n"
            f"wrong={metrics.wrong} log={MISMATCH_LOG}"
        )


def main() -> None:
    AnimalsQ1Benchmark().run()


if __name__ == "__main__":
    main()
