"""Evaluation metrics for imbalanced fraud detection and cost-based thresholds.

Cost model (per set of transactions, alert = score >= threshold):
    cost = COST_REVIEW * n_alerts + COST_MISSED_FRAUD * n_missed_frauds
Every alert costs a review (true or false alert); every fraud that is not
alerted costs the loss. If probabilities are calibrated, the optimal rule is
"alert when p * COST_MISSED_FRAUD > COST_REVIEW", i.e. p > review / missed.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import average_precision_score, precision_recall_curve


@dataclass(frozen=True)
class CostCurve:
    """Cost for every candidate threshold, from the highest score downwards.

    ``thresholds[i]`` alerts every transaction with score >= thresholds[i].
    The last entry uses ``+inf`` (no alerts at all) so "never alert" is a
    valid option.
    """

    thresholds: np.ndarray
    n_alerts: np.ndarray
    true_positives: np.ndarray
    costs: np.ndarray

    @property
    def best_index(self) -> int:
        return int(np.argmin(self.costs))

    @property
    def best_threshold(self) -> float:
        return float(self.thresholds[self.best_index])


def cost_curve(
    y_true: ArrayLike, scores: ArrayLike, cost_review: float, cost_missed: float
) -> CostCurve:
    """Compute the total cost at every distinct score used as a threshold."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    order = np.argsort(-s, kind="stable")
    s_sorted, y_sorted = s[order], y[order]

    # Last position of each distinct score: alerting at that score includes ties.
    distinct_end = np.r_[np.nonzero(np.diff(s_sorted))[0], len(s_sorted) - 1]
    tp = np.cumsum(y_sorted)[distinct_end]
    n_alerts = distinct_end + 1
    thresholds = s_sorted[distinct_end]

    # Prepend the "no alerts" option.
    thresholds = np.r_[np.inf, thresholds]
    tp = np.r_[0, tp]
    n_alerts = np.r_[0, n_alerts]
    missed = y.sum() - tp
    costs = cost_review * n_alerts + cost_missed * missed
    return CostCurve(thresholds, n_alerts, tp, costs)


def threshold_metrics(
    y_true: ArrayLike, scores: ArrayLike, threshold: float,
    cost_review: float, cost_missed: float,
) -> dict[str, float]:
    """Confusion-based metrics and cost at one threshold."""
    y = np.asarray(y_true, dtype=int)
    alert = np.asarray(scores, dtype=float) >= threshold
    tp = int((alert & (y == 1)).sum())
    fp = int((alert & (y == 0)).sum())
    fn = int((~alert & (y == 1)).sum())
    return {
        "threshold": threshold,
        "alerts": tp + fp,
        "true_positives": tp,
        "false_positives": fp,
        "missed_frauds": fn,
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
        "cost": cost_review * (tp + fp) + cost_missed * fn,
    }


def recall_at_precision(y_true: ArrayLike, scores: ArrayLike, min_precision: float) -> float:
    """Highest recall reachable while keeping precision >= ``min_precision``.

    Returns 0.0 if that precision is never reached.
    """
    precision, recall, _ = precision_recall_curve(y_true, scores)
    ok = precision >= min_precision
    return float(recall[ok].max()) if ok.any() else 0.0


def bootstrap_pr_auc(
    y_true: ArrayLike, scores: ArrayLike, n_boot: int = 200, seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for PR-AUC (resampling rows)."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        values.append(average_precision_score(y[idx], s[idx]))
    low, high = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)
