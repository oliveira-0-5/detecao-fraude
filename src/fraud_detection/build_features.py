"""Build data/processed/features.parquet from the raw PaySim CSV.

Usage:
    uv run python -m fraud_detection.build_features
"""

import time

from fraud_detection.config import FEATURES_FILE, TARGET_COL, TIME_COL
from fraud_detection.data import load_raw
from fraud_detection.features import build_features
from fraud_detection.split import check_no_time_overlap


def main() -> None:
    start = time.perf_counter()
    raw = load_raw()
    features = build_features(raw)
    check_no_time_overlap(features)

    FEATURES_FILE.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(FEATURES_FILE, index=False)

    summary = features.groupby("split", observed=True).agg(
        first_step=(TIME_COL, "min"),
        last_step=(TIME_COL, "max"),
        rows=(TARGET_COL, "size"),
        frauds=(TARGET_COL, "sum"),
        fraud_rate=(TARGET_COL, "mean"),
    )
    print(summary.to_string(float_format=lambda x: f"{x:.4%}"))
    print(f"\nSaved {len(features):,} rows to {FEATURES_FILE} "
          f"in {time.perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
