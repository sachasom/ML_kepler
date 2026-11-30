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
CLASSES = ["CONFIRMED", "CANDIDATE", "FALSE POSITIVE"]

# Columns that must never be used as features (identifiers or NASA's own
# classification outputs -> leakage).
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

# --- Features (see notebooks/01_data_exploration.ipynb, section 13) ---------
BASE_FEATURES = [
    "koi_period", "koi_duration", "koi_depth", "koi_model_snr", "koi_impact",  # transit
    "koi_prad", "koi_teq",                                                     # planet
    "koi_steff", "koi_slogg", "koi_srad", "koi_kepmag",                        # star
    "koi_tce_plnt_num", "n_koi_on_star",                                       # detection
]

# Very skewed columns: log1p before scaling
LOG_FEATURES = [
    "koi_period", "koi_duration", "koi_depth", "koi_model_snr", "koi_impact",
    "koi_prad", "koi_teq", "koi_srad", "n_koi_on_star",
]

# Missing-value indicators (see notebooks/02b_missing_values.ipynb): one column
# per block of values that are missing together.
#   koi_prad missing         -> no transit fit (the 8 fit columns are all empty)
#   koi_tce_plnt_num missing -> no TCE attached to the KOI
INDICATOR_COLUMNS = ["koi_prad", "koi_tce_plnt_num"]
