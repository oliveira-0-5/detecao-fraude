"""Tests for SHAP explanations and Portuguese reason texts."""

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from fraud_detection.explain import FraudExplainer
from fraud_detection.reasons import describe, fmt_number, fmt_percent

FEATURES = ["is_transfer", "hour", "log_amount", "dest_prev_count"]


@pytest.fixture(scope="module")
def fitted() -> tuple[lgb.LGBMClassifier, pd.DataFrame]:
    rng = np.random.default_rng(0)
    n = 3000
    X = pd.DataFrame({
        "is_transfer": rng.integers(0, 2, n),
        "hour": rng.integers(0, 24, n),
        "log_amount": rng.normal(11, 2, n),
        "dest_prev_count": rng.integers(0, 30, n),
    })
    logit = -4 + 2 * X["is_transfer"] + 2 * (X["hour"] < 7) - 0.2 * X["dest_prev_count"]
    y = rng.random(n) < 1 / (1 + np.exp(-logit))
    model = lgb.LGBMClassifier(n_estimators=50, verbose=-1, random_state=0).fit(X, y)
    X["amount"] = np.expm1(X["log_amount"])
    return model, X


def test_shap_values_add_up_to_model_log_odds(fitted) -> None:
    model, X = fitted
    ex = FraudExplainer(model, FEATURES)
    sv = ex.shap_values(X)
    margin = model.predict(X[FEATURES], raw_score=True)
    np.testing.assert_allclose(ex.base_value + sv.sum(axis=1), margin, atol=1e-6)


def test_reasons_are_sorted_and_only_increase_risk(fitted) -> None:
    model, X = fitted
    ex = FraudExplainer(model, FEATURES)
    sv = ex.shap_values(X)
    i = int(np.argmax(sv.sum(axis=1)))  # the riskiest row
    reasons = ex.reasons(X.iloc[i], sv[i], top_k=3)
    assert 1 <= len(reasons) <= 3
    values = [r.shap_value for r in reasons]
    assert values == sorted(values, reverse=True)
    assert all(r.increases_risk for r in reasons)


def test_reasons_can_include_risk_reducing_factors(fitted) -> None:
    model, X = fitted
    ex = FraudExplainer(model, FEATURES)
    sv = ex.shap_values(X)
    reasons = ex.reasons(X.iloc[0], sv[0], top_k=4, only_increasing=False, min_abs=0.0)
    assert len(reasons) == 4
    assert [abs(r.shap_value) for r in reasons] == sorted(
        [abs(r.shap_value) for r in reasons], reverse=True)


def test_negligible_contributions_are_never_reasons(fitted) -> None:
    model, X = fitted
    ex = FraudExplainer(model, FEATURES)
    row = X.iloc[0]
    sv_row = np.array([0.5, 0.005, -0.004, -0.3])
    reasons = ex.reasons(row, sv_row, top_k=4, only_increasing=False, min_abs=0.01)
    assert [r.feature for r in reasons] == ["is_transfer", "dest_prev_count"]


@pytest.mark.parametrize(
    ("feature", "row", "increases", "expected"),
    [
        ("hour", {"hour": 4}, True, "madrugada (4h)"),
        ("hour", {"hour": 14}, False, "às 14h"),
        ("dest_prev_count", {"dest_prev_count": 0}, True, "nunca recebeu"),
        ("dest_prev_count", {"dest_prev_count": 3}, True, "pouco histórico (3"),
        ("dest_count_24h", {"dest_count_24h": 1}, True, "1 transação nas"),
        ("dest_hours_since_last", {"dest_hours_since_last": np.nan}, True, "Primeira"),
        ("log_amount_vs_dest_mean", {"log_amount_vs_dest_mean": np.log(12.0)}, True,
         "12,0× acima"),
        ("log_amount_vs_dest_mean", {"log_amount_vs_dest_mean": np.nan}, True, "Sem montantes"),
        ("log_amount", {"log_amount": 14.0, "amount": 1234567.5}, True,
         "Montante elevado (1 234 567,50)"),
        ("is_transfer", {"is_transfer": 0}, True, "CASH_OUT"),
    ],
)
def test_reason_texts(feature: str, row: dict, increases: bool, expected: str) -> None:
    assert expected in describe(feature, pd.Series(row), increases)


def test_portuguese_number_format() -> None:
    assert fmt_number(1234567.891, 2) == "1 234 567,89"
    assert fmt_number(12) == "12"
    assert fmt_percent(0.967) == "96,7 %"


def test_reasons_module_does_not_import_shap() -> None:
    """The dashboard relies on reasons.py staying lightweight."""
    import ast
    from pathlib import Path

    import fraud_detection.reasons as reasons

    tree = ast.parse(Path(reasons.__file__).read_text(encoding="utf-8"))
    imported = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import | ast.ImportFrom)
        for alias in (node.names if isinstance(node, ast.Import) else [ast.alias(node.module)])
    }
    assert not imported & {"shap", "lightgbm", "sklearn"}
