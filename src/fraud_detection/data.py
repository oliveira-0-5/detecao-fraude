"""Loading the raw PaySim CSV with memory-efficient dtypes.

The raw CSV is ~470 MB. Read with default dtypes it takes ~1.5 GB in memory;
with explicit dtypes (category for strings with few values, float32 where
precision allows, int8 for flags) it takes much less. The result is cached as
Parquet, which is ~10x faster to reload than the CSV.
"""

from pathlib import Path

import pandas as pd

from fraud_detection.config import PROCESSED_DATA_DIR, RAW_DATA_FILE

# Amounts and balances are kept as float64: float32 only has ~7 significant
# digits, and balances reach tens of millions, so cents would be lost. The
# balance-consistency checks in the EDA depend on those cents.
RAW_DTYPES: dict[str, str] = {
    "step": "int16",
    "type": "category",
    "amount": "float64",
    "nameOrig": "string",
    "oldbalanceOrg": "float64",
    "newbalanceOrig": "float64",
    "nameDest": "string",
    "oldbalanceDest": "float64",
    "newbalanceDest": "float64",
    "isFraud": "int8",
    "isFlaggedFraud": "int8",
}

RAW_PARQUET_FILE: Path = PROCESSED_DATA_DIR / "paysim_raw.parquet"


def load_raw(csv_path: Path = RAW_DATA_FILE, use_cache: bool = True) -> pd.DataFrame:
    """Load the raw PaySim data, using a Parquet cache when available.

    Args:
        csv_path: Path to the original Kaggle CSV.
        use_cache: If True, read/write ``data/processed/paysim_raw.parquet``.

    Returns:
        DataFrame with one row per transaction, in the original order
        (sorted by ``step``).
    """
    if use_cache and RAW_PARQUET_FILE.exists():
        return pd.read_parquet(RAW_PARQUET_FILE)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"PaySim CSV not found at {csv_path}. Download it from Kaggle "
            "(ealaxi/paysim1) and place it in data/raw/."
        )

    df = pd.read_csv(csv_path, dtype=RAW_DTYPES)

    if use_cache:
        RAW_PARQUET_FILE.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(RAW_PARQUET_FILE, index=False)

    return df
