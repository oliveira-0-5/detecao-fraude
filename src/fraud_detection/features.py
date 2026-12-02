"""Feature engineering using only information available at transaction time.

Rules followed here (see notebooks/01_eda.ipynb for the evidence):
- Never use post-transaction or destination balances (``newbalanceOrig``,
  ``oldbalanceDest``, ``newbalanceDest``) nor ``isFlaggedFraud``: leakage.
- Account history only looks at *strictly earlier steps*. Transactions within
  the same step (hour) have no reliable order, so they are all treated as
  simultaneous and excluded from each other's history. This is conservative:
  we may lose a little signal, but we can never use the future.
- Origin-account history is not built: 99.9% of origin accounts appear once.
  Destination accounts repeat, so we describe what each destination received.
"""

import numpy as np
import pandas as pd

from fraud_detection.config import MODEL_TYPES, TARGET_COL, TIME_COL
from fraud_detection.split import assign_split

HISTORY_WINDOW_STEPS: int = 24  # "recent" = last 24 hours
BALANCE_TOLERANCE: float = 0.01  # one cent

# Model inputs. Kept as an explicit list so nothing slips in by accident.
FEATURE_COLUMNS: list[str] = [
    "is_transfer",
    "hour",
    "log_amount",
    "log_oldbalance_orig",
    "log_amount_to_balance",
    "drains_account",
    "orig_balance_zero",
    "dest_prev_count",
    "dest_count_24h",
    "dest_hours_since_last",
    "log_amount_vs_dest_mean",
]

# Raw columns kept next to the features for the dashboard and for explanations
# (never fed to the model).
METADATA_COLUMNS: list[str] = [
    TIME_COL,
    "type",
    "amount",
    "oldbalanceOrg",
    "nameOrig",
    "nameDest",
    "dest_prev_mean_amount",
]


def add_transaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features computed from the transaction row itself (pre-transaction values only).

    Logs are used because amounts and balances span 0 to ~10^8: the log makes
    the scale usable for the logistic regression and does not change the trees.
    """
    out = pd.DataFrame(index=df.index)
    out["is_transfer"] = (df["type"] == "TRANSFER").astype("int8")
    out["hour"] = (df[TIME_COL] % 24).astype("int8")
    out["log_amount"] = np.log1p(df["amount"])
    out["log_oldbalance_orig"] = np.log1p(df["oldbalanceOrg"])
    # 0 when the amount equals the whole balance, > 0 when it exceeds it.
    # This is the leak-free version of the "origin balance error": it only uses
    # the balance *before* the transaction.
    out["log_amount_to_balance"] = out["log_amount"] - out["log_oldbalance_orig"]
    out["drains_account"] = (
        (df["oldbalanceOrg"] > 0)
        & ((df["amount"] - df["oldbalanceOrg"]).abs() <= BALANCE_TOLERANCE)
    ).astype("int8")
    out["orig_balance_zero"] = (df["oldbalanceOrg"] == 0).astype("int8")
    return out


def add_destination_history(
    df: pd.DataFrame, window: int = HISTORY_WINDOW_STEPS
) -> pd.DataFrame:
    """What each destination account received in strictly earlier steps.

    Works at (destination, step) granularity: first aggregate per step, then use
    cumulative sums *minus the current step*, so only past steps count.

    Returns a DataFrame aligned with ``df`` with:
        dest_prev_count: transactions received before this step (all time).
        dest_count_24h: transactions received in the previous ``window`` steps.
        dest_hours_since_last: steps since the last earlier step with a
            transaction (NaN if none).
        dest_prev_mean_amount: mean amount received before (NaN if none).
        log_amount_vs_dest_mean: log(amount) - log(previous mean amount),
            i.e. how unusual this amount is for this destination (NaN if none).
    """
    dest_code = df["nameDest"].astype("category").cat.codes.astype("int64")
    step = df[TIME_COL].astype("int64")

    per_step = (
        pd.DataFrame({"dest": dest_code, "step": step, "amount": df["amount"]})
        .groupby(["dest", "step"], sort=True)["amount"]
        .agg(n="size", total="sum")
        .reset_index()
    )
    by_dest = per_step.groupby("dest", sort=False)
    per_step["prev_count"] = by_dest["n"].cumsum() - per_step["n"]
    per_step["prev_total"] = by_dest["total"].cumsum() - per_step["total"]
    per_step["prev_step"] = by_dest["step"].shift(1)

    # Count up to (and including) step - window - 1; the difference with
    # prev_count is the count inside [step - window, step - 1].
    per_step["cum_count"] = per_step["prev_count"] + per_step["n"]
    query = pd.DataFrame(
        {
            "row": np.arange(len(per_step)),
            "dest": per_step["dest"],
            "key": per_step["step"] - window - 1,
        }
    ).sort_values("key")
    lookup = per_step[["dest", "step", "cum_count"]].rename(
        columns={"step": "key", "cum_count": "count_before_window"}
    ).sort_values("key")
    old = pd.merge_asof(query, lookup, on="key", by="dest", direction="backward")
    old = old.set_index("row")["count_before_window"].sort_index().fillna(0)
    per_step["count_24h"] = per_step["prev_count"] - old.to_numpy()

    has_history = per_step["prev_count"] > 0
    per_step["prev_mean"] = (per_step["prev_total"] / per_step["prev_count"]).where(has_history)
    per_step["hours_since"] = per_step["step"] - per_step["prev_step"]

    keys = pd.DataFrame({"dest": dest_code, "step": step})
    merged = keys.merge(
        per_step[["dest", "step", "prev_count", "count_24h", "hours_since", "prev_mean"]],
        on=["dest", "step"],
        how="left",
        validate="many_to_one",
    )
    merged.index = df.index

    out = pd.DataFrame(index=df.index)
    out["dest_prev_count"] = merged["prev_count"].astype("int32")
    out["dest_count_24h"] = merged["count_24h"].astype("int32")
    out["dest_hours_since_last"] = merged["hours_since"].astype("float32")
    out["dest_prev_mean_amount"] = merged["prev_mean"]
    out["log_amount_vs_dest_mean"] = np.log1p(df["amount"]) - np.log1p(merged["prev_mean"])
    return out


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Full pipeline: history on all transactions, then keep TRANSFER/CASH_OUT.

    Destination history is computed on *all* transaction types (a destination's
    activity includes every transfer it received), and only afterwards do we
    keep the types the model is trained on.
    """
    history = add_destination_history(raw)
    model_rows = raw["type"].isin(MODEL_TYPES)

    base = raw.loc[model_rows]
    features = pd.concat(
        [
            base[[c for c in METADATA_COLUMNS if c in base.columns]],
            add_transaction_features(base),
            history.loc[model_rows],
        ],
        axis=1,
    )
    features["type"] = features["type"].astype(str).astype("category")
    features[TARGET_COL] = base[TARGET_COL]
    features["split"] = assign_split(features[TIME_COL])
    return features.reset_index(drop=True)
