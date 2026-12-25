"""Measure how LABELS_PER_CALL changes quality, cost and latency of the classify join.

Sends real API requests (needs the VPN and spends budget). Every run uses a fresh,
temporary API cache, so repeats are independent and the times are real.

    uv run --env-file .env python -m scripts.tune_labels_per_call \
        --query q7 --sizes 5 10 25 --repeats 3 --output results.jsonl

Size 0 means the nested strategy. The Europe filter of q7 runs once per call of this
script, so all sizes join the same airlines.
"""

import argparse
import json
import random
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from aidm_semantic_query.config import PROJECT_ROOT, load_config
from aidm_semantic_query.llm.client import LLMClient
from aidm_semantic_query.sem_ops import sem_join as sem_join_module
from aidm_semantic_query.sem_ops.common import IMAGE_SUFFIXES
from aidm_semantic_query.sem_ops.sem_filter import sem_filter
from aidm_semantic_query.sem_ops.sem_join import JoinStrategy, sem_join
from aidm_semantic_query.utils import how_to_use_api_proxy as proxy

MMQA: Path = PROJECT_ROOT / "SemBench/files/mmqa"
DATA: Path = MMQA / "data/sf_100"
NESTED_SIZE: int = 0

#: Same conditions as benchmark/mmqa_q2a.py and benchmark/mmqa_q7.py.
CONDITIONS: dict[str, str] = {
    "q2a": (
        "You will be provided with a horse racetrack name and an image. "
        "Determine if the image shows the logo of the racetrack. "
        "Racetrack: {Track}. Image: {uri:image}"
    ),
    "q7": (
        "You will be provided with an airline name and an image. "
        "Determine if the image shows the logo of the airline. "
        "Airline: {Airlines}, Image: {uri:image}"
    ),
}
EUROPE_INSTRUCTION: str = (
    "Given destinations '{Destinations}' of {Airlines}, "
    "the airline has flights to Europe."
)


def load_images() -> pd.DataFrame:
    paths: list[Path] = sorted((DATA / "images").iterdir())
    return pd.DataFrame(
        {"uri": [str(path) for path in paths if path.suffix.lower() in IMAGE_SUFFIXES]}
    )


def load_labels(query: str, client: LLMClient) -> pd.DataFrame:
    """Return the label side of the join; its first column identifies a gold row."""
    if query == "q2a":
        return pd.read_csv(DATA / "ap_warrior.csv").loc[:, ["ID", "Track"]]
    airport: pd.DataFrame = pd.read_csv(DATA / "tampa_international_airport.csv")
    europe: pd.DataFrame = sem_filter(
        airport.loc[:, ["Airlines", "Destinations"]], EUROPE_INSTRUCTION, client
    )
    return europe.loc[:, ["Airlines"]].drop_duplicates()


def load_gold(query: str) -> set[tuple[str, str]]:
    text: str = (MMQA / f"query/natural_language/{query}.json").read_text()
    return {(str(label), name) for label, name in json.loads(text)["ground_truth"]}


def cache_summary(cache_dir: Path) -> dict[str, Any]:
    """Read back what was sent: reasoning effort, and answers cut off by max_tokens."""
    efforts: Counter[str] = Counter()
    truncated: int = 0
    for path in cache_dir.glob("*.json"):
        exchange: dict[str, Any] = json.loads(path.read_text())
        efforts[exchange["request"]["reasoning_effort"]] += 1
        truncated += exchange["response"]["choices"][0]["finish_reason"] == "length"
    return {"efforts": dict(efforts), "truncated": truncated}


def run_once(
    query: str,
    size: int,
    labels_df: pd.DataFrame,
    images_df: pd.DataFrame,
    client: LLMClient,
) -> dict[str, Any]:
    """Run the join once with an empty cache and return its measurements."""
    strategy: JoinStrategy = JoinStrategy.CLASSIFY
    if size == NESTED_SIZE:
        strategy = JoinStrategy.NESTED
    else:
        sem_join_module.LABELS_PER_CALL = size
    client.reset_stats()
    with tempfile.TemporaryDirectory() as cache_name:
        proxy.CACHE_PATH = Path(cache_name)
        start: float = time.perf_counter()
        result: pd.DataFrame = sem_join(
            labels_df, images_df, CONDITIONS[query], client, strategy
        )
        elapsed_s: float = time.perf_counter() - start
        sent: dict[str, Any] = cache_summary(Path(cache_name))

    returned: set[tuple[str, str]] = {
        (str(label), Path(uri).name)
        for label, uri in zip(result[labels_df.columns[0]], result["uri"], strict=True)
    }
    gold: set[tuple[str, str]] = load_gold(query)
    return {
        "query": query,
        "size": size,
        "returned": len(returned),
        "correct": len(returned & gold),
        "gold": len(gold),
        "calls": client.stats.calls,
        "completion_tokens": client.stats.completion_tokens,
        "cost_usd": round(client.stats.cost_usd, 5),
        "time_s": round(elapsed_s, 1),
        **sent,
        "wrong": sorted(returned - gold),
        "missed": sorted(gold - returned),
    }


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", choices=sorted(CONDITIONS), required=True)
    parser.add_argument("--sizes", type=int, nargs="+", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    arguments: argparse.Namespace = parser.parse_args()

    client: LLMClient = LLMClient(load_config())
    # The filter uses the normal cache, so later calls of this script join the same rows.
    labels_df: pd.DataFrame = load_labels(arguments.query, client)
    images_df: pd.DataFrame = load_images()
    print(f"labels={labels_df.iloc[:, -1].nunique()} images={len(images_df)}")

    for repeat in range(arguments.repeats):
        # A new order per repeat, so drifting proxy load does not favour one size.
        for size in random.sample(arguments.sizes, len(arguments.sizes)):
            record: dict[str, Any] = {"repeat": repeat} | run_once(
                arguments.query, size, labels_df, images_df, client
            )
            with arguments.output.open("a") as output_file:
                output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(
                {k: v for k, v in record.items() if k not in ("wrong", "missed")},
                flush=True,
            )


if __name__ == "__main__":
    main()
