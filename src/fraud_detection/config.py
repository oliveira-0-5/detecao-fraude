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
