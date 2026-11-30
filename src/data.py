"""Data loading and target cleaning."""
import pandas as pd

from src import config


def load_data():
    """Load the KOI table and add the n_koi_on_star feature."""
    df = pd.read_csv(config.DATA_RAW)

    # There is no such row in our file, but the archive can contain some
    df = df[df[config.TARGET] != "NOT DISPOSITIONED"].copy()

    # Number of KOIs on the same star. Only counts rows, never uses the labels.
    df["n_koi_on_star"] = df.groupby("kepid")["kepid"].transform("count")

    return df.reset_index(drop=True)
