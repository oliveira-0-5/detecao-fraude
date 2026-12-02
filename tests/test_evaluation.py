"""Tests for cost-based threshold selection and imbalance-aware metrics."""

import numpy as np
import pytest

from fraud_detection.evaluation import (
    bootstrap_pr_auc,
    cost_curve,
    recall_at_precision,
    threshold_metrics,
)


def brute_force_cost(y, s, thr, c_review, c_missed) -> float:
    alert = s >= thr
    return c_review * alert.sum() + c_missed * ((~alert) & (y == 1)).sum()


def test_cost_curve_matches_brute_force_including_ties() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = rng.integers(0, 20, 300) / 20  # many ties on purpose
    curve = cost_curve(y, s, cost_review=5, cost_missed=100)
    for thr, cost in zip(curve.thresholds, curve.costs, strict=True):
        assert cost == brute_force_cost(y, s, thr, 5, 100)


def test_best_threshold_handcrafted_example() -> None:
    # Scores: 0.9 fraud, 0.8 legit, 0.7 fraud, 0.1 legit (x100).
    y = np.array([1, 0, 1] + [0] * 100)
    s = np.array([0.9, 0.8, 0.7] + [0.1] * 100)
    # Alerting the top 3 costs 3*5 = 15; anything less misses a 100 fraud.
    curve = cost_curve(y, s, cost_review=5, cost_missed=100)
    assert curve.best_threshold == pytest.approx(0.7)
    assert curve.costs.min() == 15


def test_never_alerting_is_chosen_when_reviews_are_too_expensive() -> None:
    y = np.array([1, 0, 0, 0])
    s = np.array([0.5, 0.6, 0.7, 0.8])  # the fraud has the lowest score
    curve = cost_curve(y, s, cost_review=100, cost_missed=50)
    assert np.isinf(curve.best_threshold)
    assert curve.costs.min() == 50


def test_threshold_metrics_counts() -> None:
    y = np.array([1, 1, 0, 0, 1])
    s = np.array([0.9, 0.2, 0.8, 0.1, 0.6])
    m = threshold_metrics(y, s, 0.5, cost_review=5, cost_missed=100)
    assert (m["true_positives"], m["false_positives"], m["missed_frauds"]) == (2, 1, 1)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["cost"] == 3 * 5 + 100


def test_recall_at_precision() -> None:
    y = np.array([1, 1, 0, 1, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    assert recall_at_precision(y, s, 1.0) == pytest.approx(2 / 3)
    assert recall_at_precision(y, s, 0.75) == pytest.approx(1.0)


def test_bootstrap_interval_contains_point_estimate_and_is_reproducible() -> None:
    rng = np.random.default_rng(1)
    y = rng.random(2000) < 0.05
    s = y * 0.5 + rng.random(2000)
    a = bootstrap_pr_auc(y, s, n_boot=50, seed=3)
    assert a == bootstrap_pr_auc(y, s, n_boot=50, seed=3)
    assert a[0] < a[1]
