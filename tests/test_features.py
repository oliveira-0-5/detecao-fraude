"""Tests for feature engineering, focused on correctness and absence of future leakage."""

import numpy as np
import pandas as pd
import pytest

from fraud_detection.features import (
    FEATURE_COLUMNS,
    add_destination_history,
    add_transaction_features,
    build_features,
)


def make_tx(rows: list[tuple[int, str, float, float, str]]) -> pd.DataFrame:
    """Build a minimal PaySim-like frame from (step, type, amount, oldbalanceOrg, nameDest)."""
    df = pd.DataFrame(rows, columns=["step", "type", "amount", "oldbalanceOrg", "nameDest"])
    df["nameOrig"] = [f"C_orig_{i}" for i in range(len(df))]
    df["newbalanceOrig"] = 0.0
    df["oldbalanceDest"] = 0.0
    df["newbalanceDest"] = 0.0
    df["isFraud"] = 0
    df["isFlaggedFraud"] = 0
    return df


def random_tx(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return make_tx(
        [
            (
                int(s),
                str(t),
                float(a),
                float(b),
                f"C_dest_{d}",
            )
            for s, t, a, b, d in zip(
                np.sort(rng.integers(1, 200, n)),
                rng.choice(["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN"], n),
                rng.lognormal(10, 2, n).round(2),
                rng.lognormal(10, 2, n).round(2),
                rng.integers(0, 60, n),
                strict=True,
            )
        ]
    )


# --- transaction-level features ---------------------------------------------


def test_drains_account_only_when_amount_equals_positive_balance() -> None:
    df = make_tx(
        [
            (1, "TRANSFER", 500.0, 500.0, "C1"),  # drains
            (1, "TRANSFER", 499.0, 500.0, "C1"),  # partial
            (1, "TRANSFER", 0.0, 0.0, "C1"),  # zero balance: not "draining"
            (1, "TRANSFER", 800.0, 500.0, "C1"),  # exceeds
        ]
    )
    feats = add_transaction_features(df)
    assert feats["drains_account"].tolist() == [1, 0, 0, 0]
    assert feats["orig_balance_zero"].tolist() == [0, 0, 1, 0]
    assert feats["log_amount_to_balance"].iloc[0] == pytest.approx(0.0)
    assert feats["log_amount_to_balance"].iloc[3] > 0


def test_hour_of_day_wraps_every_24_steps() -> None:
    df = make_tx([(s, "CASH_OUT", 1.0, 1.0, "C1") for s in (1, 23, 24, 25, 48)])
    assert add_transaction_features(df)["hour"].tolist() == [1, 23, 0, 1, 0]


# --- destination history ------------------------------------------------------


def test_destination_history_uses_only_strictly_earlier_steps() -> None:
    df = make_tx(
        [
            (1, "TRANSFER", 100.0, 0.0, "D"),
            (1, "TRANSFER", 300.0, 0.0, "D"),  # same step: not each other's history
            (5, "TRANSFER", 1000.0, 0.0, "D"),
            (5, "TRANSFER", 50.0, 0.0, "OTHER"),
            (40, "TRANSFER", 10.0, 0.0, "D"),
        ]
    )
    hist = add_destination_history(df, window=24)

    assert hist["dest_prev_count"].tolist() == [0, 0, 2, 0, 3]
    # Step 40 looks at steps 16..39 -> nothing; steps 1 and 5 are older than 24h.
    assert hist["dest_count_24h"].tolist() == [0, 0, 2, 0, 0]
    assert np.isnan(hist["dest_hours_since_last"].iloc[0])
    assert hist["dest_hours_since_last"].iloc[2] == 4
    assert hist["dest_hours_since_last"].iloc[4] == 35
    assert hist["dest_prev_mean_amount"].iloc[2] == pytest.approx(200.0)
    assert hist["dest_prev_mean_amount"].iloc[4] == pytest.approx(1400.0 / 3)
    assert np.isnan(hist["log_amount_vs_dest_mean"].iloc[0])


def test_window_boundary_is_inclusive_of_step_minus_window() -> None:
    df = make_tx([(1, "TRANSFER", 1.0, 0.0, "D"), (25, "TRANSFER", 1.0, 0.0, "D"),
                  (26, "TRANSFER", 1.0, 0.0, "D")])
    hist = add_destination_history(df, window=24)
    # Step 25 window = [1, 24] includes step 1; step 26 window = [2, 25] excludes it.
    assert hist["dest_count_24h"].tolist() == [0, 1, 1]


def test_no_future_leakage_features_unchanged_when_future_is_removed() -> None:
    """Removing or changing every transaction after step S must not change any
    feature of transactions at or before S. This is the core leakage test."""
    df = random_tx()
    cutoff = 100
    full = add_destination_history(df).join(add_transaction_features(df))

    past_only = df[df["step"] <= cutoff]
    partial = add_destination_history(past_only).join(add_transaction_features(past_only))
    pd.testing.assert_frame_equal(full.loc[past_only.index], partial, check_dtype=False)

    # Also: tamper with the future (amounts x1000) -> past features identical.
    tampered = df.copy()
    tampered.loc[tampered["step"] > cutoff, "amount"] *= 1000
    tampered_feats = add_destination_history(tampered).join(add_transaction_features(tampered))
    pd.testing.assert_frame_equal(
        full.loc[past_only.index], tampered_feats.loc[past_only.index], check_dtype=False
    )


def test_history_matches_naive_loop() -> None:
    """The vectorised implementation agrees with a slow, obviously-correct loop."""
    df = random_tx(n=400, seed=1)
    hist = add_destination_history(df, window=24)
    for i, row in df.iterrows():
        past = df[(df["nameDest"] == row["nameDest"]) & (df["step"] < row["step"])]
        recent = past[past["step"] >= row["step"] - 24]
        assert hist.at[i, "dest_prev_count"] == len(past)
        assert hist.at[i, "dest_count_24h"] == len(recent)
        if len(past):
            assert hist.at[i, "dest_prev_mean_amount"] == pytest.approx(past["amount"].mean())
            assert hist.at[i, "dest_hours_since_last"] == row["step"] - past["step"].max()


# --- full pipeline ----------------------------------------------------------------


def test_build_features_keeps_only_model_types_and_no_leaky_columns() -> None:
    feats = build_features(random_tx())
    assert set(feats["type"].unique()) <= {"TRANSFER", "CASH_OUT"}
    for leaky in ("newbalanceOrig", "oldbalanceDest", "newbalanceDest", "isFlaggedFraud"):
        assert leaky not in feats.columns
    assert set(FEATURE_COLUMNS) <= set(feats.columns)
    assert "step" not in FEATURE_COLUMNS  # absolute time is not a feature
