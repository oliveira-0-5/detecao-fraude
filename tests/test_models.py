"""Tests for the imbalance handling and model factories."""

import numpy as np
import pandas as pd

from fraud_detection.models import (
    FEATURE_SETS,
    ORIGIN_BALANCE_FEATURES,
    lgbm_search_space,
    make_logreg,
    undersample,
)


def imbalanced(n: int = 1000, n_fraud: int = 10) -> tuple[pd.DataFrame, pd.Series]:
    y = pd.Series([1] * n_fraud + [0] * (n - n_fraud)).sample(frac=1, random_state=0)
    X = pd.DataFrame({"x": np.arange(n)}, index=y.index)
    return X, y


def test_undersample_keeps_every_fraud_and_the_requested_ratio() -> None:
    X, y = imbalanced()
    Xs, ys = undersample(X, y, ratio=5, seed=1)
    assert ys.sum() == y.sum()
    assert (ys == 0).sum() == 5 * y.sum()
    assert Xs.index.equals(ys.index)


def test_undersample_is_reproducible_and_keeps_order() -> None:
    X, y = imbalanced()
    a, _ = undersample(X, y, ratio=5, seed=1)
    b, _ = undersample(X, y, ratio=5, seed=1)
    assert a.index.equals(b.index)
    positions = [X.index.get_loc(i) for i in a.index]
    assert positions == sorted(positions)


def test_no_balance_set_excludes_origin_balance_features() -> None:
    assert not set(ORIGIN_BALANCE_FEATURES) & set(FEATURE_SETS["no_balance"])
    assert set(ORIGIN_BALANCE_FEATURES) <= set(FEATURE_SETS["full"])


def test_search_space_is_reproducible() -> None:
    assert lgbm_search_space(5, seed=3) == lgbm_search_space(5, seed=3)


def test_logreg_handles_missing_history_values() -> None:
    X = pd.DataFrame({"hour": [1, 3, 14, 20] * 5, "a": [1.0, np.nan, 3.0, 4.0] * 5})
    y = pd.Series([0, 1, 0, 0] * 5)
    model = make_logreg(["hour", "a"]).fit(X, y)
    assert model.predict_proba(X).shape == (20, 2)
