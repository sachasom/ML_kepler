"""Project-wide constants: paths, random seed, split sizes.

Every path is built from the repository root so the code runs the same way
on every machine (reproducibility requirement).
"""
from pathlib import Path

# --- Paths -----------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT_DIR / "data" / "raw" / "cumulative.csv"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
FIGURES_DIR = ROOT_DIR / "results" / "figures"
METRICS_DIR = ROOT_DIR / "results" / "metrics"

# --- Reproducibility -------------------------------------------------------
RANDOM_STATE = 42

# --- Split (train / validation / test) -------------------------------------
TEST_SIZE = 0.15
VAL_SIZE = 0.15
CV_FOLDS = 5

# --- Target ----------------------------------------------------------------
TARGET = "koi_disposition"

# Columns that must never be used as features (identifiers or NASA's own
# classification outputs -> leakage). To be completed during EDA.
EXCLUDED_COLUMNS = [
    "rowid",
    "kepid",
    "kepoi_name",
    "kepler_name",
    "koi_pdisposition",
    "koi_score",
]

# NASA vetting flags: experiments are run with and without them.
FP_FLAGS = ["koi_fpflag_nt", "koi_fpflag_ss", "koi_fpflag_co", "koi_fpflag_ec"]
