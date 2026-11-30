"""Train/validation/test split and preprocessing pipeline.

Every transformer lives in the pipeline, so it is only fitted on the data
passed to .fit() (the training set, or the training folds during CV).
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src import config


def split_data(df):
    """Stratified 70/15/15 split with a fixed seed. Returns train, val, test."""
    train_val, test = train_test_split(
        df,
        test_size=config.TEST_SIZE,
        stratify=df[config.TARGET],
        random_state=config.RANDOM_STATE,
    )
    # We want 15% of the whole data, i.e. 0.15 / 0.85 of what is left
    val_size = config.VAL_SIZE / (1 - config.TEST_SIZE)
    train, val = train_test_split(
        train_val,
        test_size=val_size,
        stratify=train_val[config.TARGET],
        random_state=config.RANDOM_STATE,
    )
    return train, val, test


def make_preprocessor(features, add_indicator=False):
    """Median imputation, log1p on the skewed columns, then standard scaling.

    add_indicator=True also adds two 0/1 columns: "no transit fit" and
    "no TCE" (config.INDICATOR_COLUMNS, chosen in notebook 02b).
    """
    log_cols = [c for c in features if c in config.LOG_FEATURES]
    other_cols = [c for c in features if c not in config.LOG_FEATURES]

    log_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    other_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    steps = [("log", log_pipe, log_cols), ("other", other_pipe, other_cols)]
    if add_indicator:
        # features="all": always one column per listed feature, even if a
        # training fold happens to have no missing value in it
        steps.append(("missing", MissingIndicator(features="all"), config.INDICATOR_COLUMNS))

    return ColumnTransformer(steps)
