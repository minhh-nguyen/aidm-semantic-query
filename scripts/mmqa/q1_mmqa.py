# File: files/mmqa/query/bigquery/q1.sql
# SQL
# WITH movie_with_director AS (
#   SELECT t.title, AI.GENERATE(
#       prompt => ("Extract the director name from the following movie
#       description: ", t.text)
#   ).result AS director
#   FROM mmqa.ben_piazza_text_data t
# )
# SELECT t2.director
#     FROM mmqa.ben_piazza t1
# JOIN movie_with_director t2
# ON t1.Title = t2.title
# WHERE t1.Role = "Bob Whitewood";

import json
from pathlib import Path

import duckdb
import pandas as pd

from aidm_semantic_query.config import PROJECT_ROOT, Config, load_config, setup_logging
from aidm_semantic_query.llm.client import LLMClient
from aidm_semantic_query.plan.node import Project, SemMap, TableScan

DATA = Path(PROJECT_ROOT / "SemBench/files/mmqa/data/sf_100")
BEN_PIAZZA_DATA = DATA / "ben_piazza.csv"
BEN_PIAZZA_TEXT_DATA = DATA / "ben_piazza_text_data.csv"
GROUND_TRUTH = PROJECT_ROOT / "SemBench/files/mmqa/query/natural_language/q1.json"


def run_q1(data: pd.DataFrame, client: LLMClient) -> pd.DataFrame:
    """Plan: TableScan -> SemMap -> Project(id, category)."""
    connection: duckdb.DuckDBPyConnection = duckdb.connect()
    # Register only the columns the engine needs, with a plain-text description.
    roles = pd.read_csv(BEN_PIAZZA_DATA)
    connection.register("roles", roles)  # ben_piazza.csv

    table_name = "texts"
    connection.register(table_name, data)  # ben_piazza_text_data.csv
    connection.execute(
        """
        CREATE VIEW whitewood AS
        SELECT t.title, t.text
        FROM roles r
        JOIN texts t ON r.Title = t.title
        WHERE r.Role = 'Bob Whitewood'
        """
    )

    scan = TableScan(
        connection=connection,
        table="whitewood",
        columns=("title", "text"),
    )

    # Only text columns reach the model; brandName and articleType are the ground truth,
    # so they are used for scoring and never named in the instruction.
    map_instruction: str = (
        "Extract the director name from the following movie description: {text}"
    )
    mapped = SemMap(
        instruction=map_instruction,
        child=scan,
        client=client,
        output_columns={"director": "name of the director"},
    )
    projected = Project(columns=("director",), child=mapped)
    return pd.DataFrame(data=projected, columns=["director"])


def normalize(name: str) -> str:
    """Same normalisation as SemBench: strip spaces and quotes, lower-case."""
    return name.strip(' "').lower()


def evaluate(result: pd.DataFrame) -> tuple[float, float]:
    """Precision and recall of the returned directors against SemBench's answer."""
    gold_names: list[str] = json.loads(GROUND_TRUTH.read_text())["ground_truth"]
    gold: set[str] = {normalize(name) for name in gold_names}
    # dropna: a director is None when the model never returned usable JSON.
    returned: set[str] = {normalize(name) for name in result["director"].dropna()}
    correct: int = len(returned & gold)
    precision: float = correct / len(returned) if returned else 0.0
    recall: float = correct / len(gold) if gold else 0.0
    return precision, recall


def main() -> None:
    config: Config = load_config()
    setup_logging(config)
    client: LLMClient = LLMClient(config)
    texts: pd.DataFrame = pd.read_csv(BEN_PIAZZA_TEXT_DATA)

    result: pd.DataFrame = run_q1(texts, client)
    precision, recall = evaluate(result)
    print(result)
    print(f"precision={precision:.2f} recall={recall:.2f}")
    print(client.stats)


if __name__ == "__main__":
    main()
