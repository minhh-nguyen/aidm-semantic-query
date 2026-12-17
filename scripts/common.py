import IPython.display
import pandas as pd


def show(df: pd.DataFrame | pd.Series):
    IPython.display.display(df)
