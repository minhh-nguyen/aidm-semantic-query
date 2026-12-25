# Match horse racetracks to images of their logos.
# File: files/mmqa/query/bigquery/q2a.sql
# SELECT t.ID, i.uri
#   FROM mmqa.ap_warrior t, mmqa.images i
#   WHERE AI.IF(
#       STRUCT(
#       "You will be provided with a horse racetrack name and an image. ",
#       "Determine if the image shows the logo of the racetrack. ",
#       "Racetrack: ", t.Track, ", Image: ", i.uri
#       )
#   );

import json
from pathlib import Path

import duckdb
import pandas as pd

from aidm_semantic_query.benchmark import QueryBenchmark, precision_recall
from aidm_semantic_query.config import PROJECT_ROOT
from aidm_semantic_query.llm.client import LLMClient
from aidm_semantic_query.plan.node import Project, SemJoin, TableScan

DATA = Path(PROJECT_ROOT / "SemBench/files/mmqa/data/sf_100")
AP_WARRIOR = DATA / "ap_warrior.csv"
GROUND_TRUTH = Path(
    PROJECT_ROOT / "SemBench/files/mmqa/query/natural_language/q2a.json"
)


def run_q2a(data: pd.DataFrame, client: LLMClient) -> pd.DataFrame:
    connection: duckdb.DuckDBPyConnection = duckdb.connect()

    image_dir = DATA / "images"
    image_blob: list[dict[str, str | int]] = []
    for path in sorted(image_dir.iterdir()):
        if path.suffix == ".png" or path.suffix == ".jpg":
            image_blob.append({"uri": str(path)})

    images_blob: pd.DataFrame = pd.DataFrame(image_blob)

    connection.register("images", images_blob)  # blob from images
    connection.register("ap_warrior", data)  # ap_warrior.csv

    track_scan = TableScan(
        connection=connection,
        table="ap_warrior",
        columns=("ID", "Track"),
    )
    images_scan = TableScan(connection=connection, table="images", columns=("uri",))

    sem_joined: SemJoin = SemJoin(
        left_node=images_scan,
        right_node=track_scan,
        # Stricter than the wording in q2a.sql: with that wording the model also
        # accepted icons and other clubs' crests. "Hosts it" keeps the meet
        # "Oak Tree at Santa Anita Park" matching the Santa Anita Park logo.
        condition=(
            "The image is a logo of the racetrack, showing in readable text the name "
            "of the racetrack or of the venue that hosts it. A generic icon, the "
            "emblem of another organization or a photo is not such a logo. "
            "Racetrack: {Track}. Image: {uri:image}"
        ),
        client=client,
    )

    projected = Project(columns=("ID", "uri"), child=sem_joined)
    return pd.DataFrame(data=projected, columns=["ID", "uri"])


def evaluate(result: pd.DataFrame) -> tuple[float, float]:
    """Compare (ID, image file name) pairs with the ground truth."""
    gold_rows: list[list[int | str]] = json.loads(GROUND_TRUTH.read_text())[
        "ground_truth"
    ]
    gold: set[tuple[int, str]] = {
        (int(row_id), str(name)) for row_id, name in gold_rows
    }
    # The ground truth holds file names only, the result holds full paths.
    returned: set[tuple[int, str]] = {
        (int(row_id), Path(uri).name)
        for row_id, uri in zip(result["ID"], result["uri"], strict=True)
    }
    return precision_recall(returned, gold)


class MmqaQ2aBenchmark(QueryBenchmark[pd.DataFrame, tuple[float, float]]):
    def load_data(self) -> pd.DataFrame:
        return pd.read_csv(AP_WARRIOR)

    def run_plan(self, data: pd.DataFrame, client: LLMClient) -> pd.DataFrame:
        return run_q2a(data, client)

    def evaluate(self, result: pd.DataFrame, data: pd.DataFrame) -> tuple[float, float]:
        return evaluate(result)

    def format_metrics(self, metrics: tuple[float, float]) -> str:
        precision, recall = metrics
        return f"precision={precision:.4f} recall={recall:.4f}"


def main() -> None:
    MmqaQ2aBenchmark().run()


if __name__ == "__main__":
    main()
