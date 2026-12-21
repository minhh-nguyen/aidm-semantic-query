# File: files/animals/query/bigquery/Q10.sql
#
# -- Q10: What is the city and station with most associated pictures showing zebras?
# -- Ground truth: select city, stationID from ImageData where Species LIKE
# '%ZEBRA%' group by city, stationID order by count(*) DESC limit 1;
#
# SELECT City AS city, StationID AS stationID
# FROM animals_dataset.image_data_mm
# WHERE AI.IF(('Does this image contain a zebra?', image))
# GROUP BY City, StationID
# ORDER BY COUNT(*) DESC
# LIMIT 1;

from collections import Counter
from pathlib import Path
from typing import NamedTuple, cast

import duckdb
import pandas as pd

from aidm_semantic_query.benchmark import (
    QueryBenchmark,
    connect_with_tables,
)
from aidm_semantic_query.config import PROJECT_ROOT
from aidm_semantic_query.llm.client import LLMClient
from aidm_semantic_query.plan.node import (
    GroupBy,
    Limit,
    OrderBy,
    Project,
    SemFilter,
    TableScan,
)
from aidm_semantic_query.sem_ops.common import IMAGE_COLUMN_PATTERN, check_image_columns

IMAGE_DATA_CSV: Path = (
    PROJECT_ROOT / "SemBench/files/animals/data/sf_200/image_data.csv"
)


def run_q10(images_df: pd.DataFrame, client: LLMClient) -> pd.DataFrame:
    """Return the (City, StationID) with the most images the model calls a zebra."""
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
    scan: TableScan = TableScan(
        connection=connection,
        table="images",
        columns=("ImagePath", "City", "StationID"),
    )
    # Same instruction as Q1, so the requests are answered from Q1's cache.
    filtered: SemFilter = SemFilter(instruction=instruction, child=scan, client=client)
    grouped: GroupBy = GroupBy(group_columns=("City", "StationID"), child=filtered)
    ordered: OrderBy = OrderBy(sort_column="row_count", child=grouped, descending=True)
    top_station: Limit = Limit(num_rows=1, child=ordered)
    projected: Project = Project(columns=("City", "StationID"), child=top_station)
    return pd.DataFrame(data=projected, columns=["City", "StationID"])


def gold_mask(images_df: pd.DataFrame) -> pd.Series:
    """Gold is the SQL "Species LIKE '%ZEBRA%'", computed on the labels only."""

    return cast(pd.Series, images_df["Species"].str.contains("ZEBRA", na=False))


def gold_top_stations(images_df: pd.DataFrame) -> list[tuple[str, str]]:
    """All stations that share the highest zebra count; SQL may return any of them."""

    zebra_images: pd.DataFrame = cast(pd.DataFrame, images_df[gold_mask(images_df)])
    cities: list[str] = cast(list[str], zebra_images["City"].tolist())
    station_ids: list[str] = cast(list[str], zebra_images["StationID"].tolist())

    zebra_count_per_station: Counter[tuple[str, str]] = Counter(
        zip(cities, station_ids, strict=True)
    )
    highest_count: int = max(zebra_count_per_station.values(), default=0)
    return [
        station
        for station, zebra_count in zebra_count_per_station.items()
        if zebra_count == highest_count
    ]


class AnimalsQ10Metrics(NamedTuple):
    predicted: tuple[str, str] | None
    gold: list[tuple[str, str]]
    correct: bool


class AnimalsQ10Benchmark(QueryBenchmark[pd.DataFrame, AnimalsQ10Metrics]):
    """Find the station with the most zebra pictures."""

    def load_data(self) -> pd.DataFrame:
        return pd.read_csv(IMAGE_DATA_CSV)

    def run_plan(self, data: pd.DataFrame, client: LLMClient) -> pd.DataFrame:
        return run_q10(data, client)

    def evaluate(self, result: pd.DataFrame, data: pd.DataFrame) -> AnimalsQ10Metrics:
        # The result is empty when the model finds no zebra at all.
        predicted: tuple[str, str] | None = next(
            iter(result.itertuples(index=False, name=None)),
            None,
        )
        gold: list[tuple[str, str]] = gold_top_stations(data)
        return AnimalsQ10Metrics(predicted, gold, predicted in gold)

    def format_metrics(self, metrics: AnimalsQ10Metrics) -> str:
        # SemBench scores Q10 all or nothing: one returned pair, any tied gold pair counts.
        score: float = 1.0 if metrics.correct else 0.0
        return (
            f"predicted={metrics.predicted} gold={metrics.gold}\n"
            f"precision={score:.2f} recall={score:.2f} f1={score:.2f}"
        )


def main() -> None:
    AnimalsQ10Benchmark().run()


if __name__ == "__main__":
    main()
