"""Central project configuration: paths, random seed and column names.

Everything that more than one module needs to agree on lives here, so that
changing a path or the seed is a one-line change.
"""

from pathlib import Path

# --- Reproducibility --------------------------------------------------------
SEED: int = 42

# --- Paths ------------------------------------------------------------------
# config.py lives in <root>/src/fraud_detection/, so the root is two levels up.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

RAW_DATA_FILE: Path = RAW_DATA_DIR / "PS_20174392719_1491204439457_log.csv"

# --- Columns ----------------------------------------------------------------
TIME_COL: str = "step"  # 1 step = 1 hour of simulated time
TARGET_COL: str = "isFraud"

# Fraud only occurs in these transaction types (see notebooks/01_eda.ipynb).
MODEL_TYPES: tuple[str, ...] = ("TRANSFER", "CASH_OUT")

# --- Temporal split (inclusive step ranges) -----------------------------------
# Day d covers steps 24*d + 1 .. 24*(d + 1). Only days 0-16 are used for
# train/val/test because legitimate volume collapses from day 17 onwards and the
# fraud rate jumps 15-30x (EDA, section 7). Days 17-30 are kept apart as a
# drift stress test that is never used for training or tuning.
SPLIT_STEPS: dict[str, tuple[int, int]] = {
    "train": (1, 264),  # days 0-10
    "val": (265, 336),  # days 11-13
    "test": (337, 408),  # days 14-16
    "drift": (409, 743),  # days 17-30
}

FEATURES_FILE: Path = PROCESSED_DATA_DIR / "features.parquet"

# --- Business cost assumptions (explicit and deliberately simple) ------------
# Every alert is reviewed by an analyst: ~10 minutes at ~30 EUR/hour = 5 EUR.
# A missed fraud costs a fixed 500 EUR (typical order of magnitude for card/
# mobile fraud losses plus handling). PaySim amounts are synthetic and inflated,
# so a fixed loss is used instead of the transaction amount. Sensitivity to
# this choice is reported in reports/resultados.md.
COST_REVIEW: float = 5.0
COST_MISSED_FRAUD: float = 500.0

MAIN_MODEL: str = "lgbm_no_balance"
