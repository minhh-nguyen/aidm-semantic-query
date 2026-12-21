from pathlib import Path

import IPython.display
import pandas as pd


def show(df: pd.DataFrame | pd.Series):
    IPython.display.display(df)


def normalize(name: str) -> str:
    """Same normalisation as SemBench: strip spaces and quotes, lower-case."""
    return name.strip(' "').lower()
