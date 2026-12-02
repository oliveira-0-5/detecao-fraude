"""Pure logic behind the Streamlit dashboard (no Streamlit, no model, no shap).

Kept separate from app.py so it can be unit-tested and so the app only needs
pandas/numpy at runtime.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ThresholdSummary:
    threshold: float
    alerts: int
    frauds_caught: int
    total_frauds: int
    alerts_per_day: float
    precision: float
    recall: float
    cost_per_day: float
    cost_no_model_per_day: float


def summarize_threshold(
    scores: np.ndarray, labels: np.ndarray, threshold: float, days: float,
    cost_review: float, cost_missed: float,
) -> ThresholdSummary:
    """Operational metrics if every transaction with score >= threshold is alerted."""
    alert = scores >= threshold
    alerts = int(alert.sum())
    caught = int((alert & (labels == 1)).sum())
    total = int(labels.sum())
    cost = cost_review * alerts + cost_missed * (total - caught)
    return ThresholdSummary(
        threshold=threshold,
        alerts=alerts,
        frauds_caught=caught,
        total_frauds=total,
        alerts_per_day=alerts / days,
        precision=caught / alerts if alerts else float("nan"),
        recall=caught / total if total else float("nan"),
        cost_per_day=cost / days,
        cost_no_model_per_day=cost_missed * total / days,
    )


def threshold_curve(
    scores: np.ndarray, labels: np.ndarray, thresholds: np.ndarray, days: float,
    cost_review: float, cost_missed: float,
) -> pd.DataFrame:
    """Vectorised version of ``summarize_threshold`` over many thresholds."""
    order = np.argsort(scores)
    sorted_scores = scores[order]
    # Frauds with score >= t = total - frauds strictly below t.
    cum_frauds = np.r_[0, np.cumsum(labels[order])]
    below = np.searchsorted(sorted_scores, thresholds, side="left")
    alerts = len(scores) - below
    caught = cum_frauds[-1] - cum_frauds[below]
    total = cum_frauds[-1]
    cost = cost_review * alerts + cost_missed * (total - caught)
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(alerts > 0, caught / alerts, np.nan)
    return pd.DataFrame({
        "threshold": thresholds,
        "alerts_per_day": alerts / days,
        "recall": caught / total,
        "precision": precision,
        "cost_per_day": cost / days,
    })


def slider_options(min_threshold: float, max_threshold: float, n: int,
                   include: float) -> list[float]:
    """Log-spaced thresholds (fine where it matters, at low probabilities),
    always containing ``include`` (the threshold chosen on validation)."""
    grid = np.geomspace(min_threshold, max_threshold, n)
    # The exact value (not rounded): metrics must match reports/resultados.md.
    values = {float(f"{v:.3g}") for v in grid} | {include}
    return sorted(values)


def when_label(step: int) -> str:
    """'Dia 14 · 04h' for a PaySim step (1 step = 1 hour, day 0 = steps 1-24)."""
    return f"Dia {(step - 1) // 24} · {step % 24:02d}h"
