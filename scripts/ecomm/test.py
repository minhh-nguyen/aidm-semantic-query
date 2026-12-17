# %% import libs
import logging
import sys
from pathlib import Path

import duckdb
import pandas as pd

from aidm_semantic_query.config import PROJECT_ROOT, Config, load_config, setup_logging

sys.path.insert(0, str(Path.cwd().parent))

# %% Setup
logger: logging.Logger = logging.getLogger(__name__)
STYLES_PARQUET: Path = (
    PROJECT_ROOT / "SemBench/files/ecomm/data/fashion_product_images/styles.parquet"
)
STYLES_DETAILS_PARQUET: Path = (
    PROJECT_ROOT
    / "SemBench/files/ecomm/data/fashion_product_images/styles_details.parquet"
)
SAMPLE_ROWS: int = 20
config = load_config()
setup_logging(config=config)

# %% query
styles: pd.DataFrame = pd.read_parquet(STYLES_PARQUET).tohead(SAMPLE_ROWS)
styles_details: pd.DataFrame = pd.read_parquet(STYLES_DETAILS_PARQUET)


# %%
styles_details.columns.sort_values()
# %%
result: pd.Series | pd.DataFrame = styles_details[
    styles_details["brandName"] == "Reebok"
]


from common import show

show(df=result.head())
result.count()
print("Length of result: len(result) \n")
len(result)


# %%
a = result[result["articleType"].str.get("typeName") == "Backpacks"]
a
