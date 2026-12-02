"""Tests for the dashboard logic (threshold metrics must match the evaluation code)."""

import numpy as np
import pytest

from fraud_detection.dashboard import (
    capacity_for_threshold,
    capacity_options,
    risk_level,
    strength_label,
    summarize_threshold,
    threshold_curve,
    threshold_for_capacity,
    when_label,
)
from fraud_detection.evaluation import threshold_metrics


@pytest.fixture
def data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    labels = (rng.random(5000) < 0.02).astype(int)
    scores = np.clip(labels * 0.3 + rng.random(5000) * 0.7, 0, 1).round(3)  # ties
    return scores, labels


def test_summary_matches_evaluation_module(data) -> None:
    scores, labels = data
    s = summarize_threshold(scores, labels, 0.5, days=2, cost_review=5, cost_missed=500)
    m = threshold_metrics(labels, scores, 0.5, cost_review=5, cost_missed=500)
    assert s.alerts == m["alerts"]
    assert s.frauds_caught == m["true_positives"]
    assert s.cost_per_day == pytest.approx(m["cost"] / 2)
    assert s.precision == pytest.approx(m["precision"])
    assert s.recall == pytest.approx(m["recall"])


def test_vectorised_curve_matches_single_threshold(data) -> None:
    scores, labels = data
    thresholds = np.array([0.0, 0.1, 0.5, 0.731, 0.999, 1.5])
    curve = threshold_curve(scores, labels, thresholds, 3, 5, 500)
    for t, row in zip(thresholds, curve.itertuples(), strict=True):
        s = summarize_threshold(scores, labels, t, 3, 5, 500)
        assert row.alerts_per_day == pytest.approx(s.alerts_per_day)
        assert row.cost_per_day == pytest.approx(s.cost_per_day)
        assert row.recall == pytest.approx(s.recall)


def test_no_alerts_costs_every_fraud(data) -> None:
    scores, labels = data
    s = summarize_threshold(scores, labels, 2.0, days=1, cost_review=5, cost_missed=500)
    assert s.alerts == 0
    assert s.cost_per_day == s.cost_no_model_per_day == 500 * labels.sum()


def test_capacity_and_threshold_are_inverse() -> None:
    scores = np.linspace(0, 1, 3001)[::-1]  # distinct scores
    for per_day in (10, 100, 500):
        thr = threshold_for_capacity(scores, per_day, days=3)
        assert capacity_for_threshold(scores, thr, days=3) == pytest.approx(per_day)


def test_capacity_beyond_data_alerts_everything_and_zero_alerts_nothing() -> None:
    scores = np.array([0.9, 0.5, 0.1])
    assert threshold_for_capacity(scores, 100, days=1) == pytest.approx(0.1)
    assert np.isinf(threshold_for_capacity(scores, 0, days=1))


def test_risk_levels_and_strength() -> None:
    assert [risk_level(p) for p in (0.97, 0.5, 0.3, 0.1, 0.004)] == [
        "Alto", "Alto", "Médio", "Médio", "Baixo"]
    assert [strength_label(v) for v in (2.5, -1.0, 0.5, 0.05)] == [
        "forte", "forte", "moderado", "ligeiro"]


def test_capacity_options_include_optimum_and_respect_maximum() -> None:
    opts = capacity_options(optimal=4652.3, max_capacity=9000)
    assert 4650 in opts
    assert max(opts) <= 9000
    assert opts == sorted(opts)


def test_when_label() -> None:
    assert when_label(337) == "Dia 14 · 01h"
    assert when_label(360) == "Dia 14 · 00h"
    assert when_label(408) == "Dia 16 · 00h"
