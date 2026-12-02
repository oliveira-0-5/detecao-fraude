"""Export the small files the Streamlit dashboard needs (committed to Git).

- app_data/scores.parquet: calibrated score + label + step for EVERY test
  transaction (~525k rows, a few MB). The threshold slider computes alerts/day,
  frauds caught and cost on the full test period, with no sampling error.
- app_data/queue.parquet: details and precomputed SHAP values only for the
  transactions that can ever appear as alerts (score >= MIN_THRESHOLD).
- app_data/meta.json: threshold chosen on validation, cost assumptions, etc.

Precomputing SHAP means the app needs neither shap nor the model at runtime:
it starts fast and stays far below the ~1 GB memory limit of Community Cloud.

Usage:
    uv run python -m fraud_detection.export_app_data
"""

import json

import joblib
import numpy as np
import pandas as pd

from fraud_detection.config import (
    FEATURES_FILE,
    MAIN_MODEL,
    MODELS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    SPLIT_STEPS,
    TARGET_COL,
)
from fraud_detection.explain import FraudExplainer
from fraud_detection.models import CalibratedModel

APP_DATA_DIR = PROJECT_ROOT / "app_data"
MIN_THRESHOLD: float = 0.001  # lowest value offered by the slider

QUEUE_COLUMNS: list[str] = [
    "step", "type", "amount", "nameOrig", "nameDest", "dest_prev_mean_amount", TARGET_COL,
]  # "hour" and the other model inputs are added from model.features


def main() -> None:
    test = pd.read_parquet(FEATURES_FILE, filters=[("split", "==", "test")])
    model: CalibratedModel = joblib.load(MODELS_DIR / f"{MAIN_MODEL}_calibrated.joblib")
    threshold_info = json.loads((MODELS_DIR / "threshold.json").read_text())
    test["score"] = model.predict_proba(test)

    APP_DATA_DIR.mkdir(exist_ok=True)
    scores = pd.DataFrame({
        "step": test["step"].astype("int16"),
        "score": test["score"].astype("float32"),
        TARGET_COL: test[TARGET_COL].astype("int8"),
    })
    scores.to_parquet(APP_DATA_DIR / "scores.parquet", index=False)

    queue = test[test["score"] >= MIN_THRESHOLD].copy()
    explainer = FraudExplainer(model.model, model.features)
    shap_values = explainer.shap_values(queue).astype("float32")
    shap_cols = {f"shap_{f}": shap_values[:, i] for i, f in enumerate(model.features)}
    queue = pd.concat(
        [
            queue[QUEUE_COLUMNS + model.features].reset_index(drop=True),
            pd.DataFrame({"score": queue["score"].astype("float32").to_numpy(), **shap_cols}),
        ],
        axis=1,
    )
    queue.insert(0, "tx_id", np.arange(len(queue)))
    queue["type"] = queue["type"].astype(str)
    queue.to_parquet(APP_DATA_DIR / "queue.parquet", index=False)

    test_metrics = json.loads((REPORTS_DIR / "test_metrics.json").read_text())
    main_metrics = next(r for r in test_metrics["test"] if r["model"] == MAIN_MODEL)
    first, last = SPLIT_STEPS["test"]
    meta = {
        "model": MAIN_MODEL,
        "features": model.features,
        "base_value": explainer.base_value,
        "threshold": threshold_info["threshold"],
        "cost_review": threshold_info["cost_review"],
        "cost_missed_fraud": threshold_info["cost_missed_fraud"],
        "min_threshold": MIN_THRESHOLD,
        "test_first_step": first,
        "test_last_step": last,
        "test_days": (last - first + 1) / 24,
        "test_pr_auc": main_metrics["pr_auc"],
    }
    (APP_DATA_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    sizes = {p.name: f"{p.stat().st_size / 1e6:.1f} MB" for p in APP_DATA_DIR.iterdir()}
    print(f"scores: {len(scores):,} rows | queue: {len(queue):,} rows | {sizes}")


if __name__ == "__main__":
    main()
