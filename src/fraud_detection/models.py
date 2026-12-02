"""Model definitions: feature sets, baselines, logistic regression and LightGBM.

Class imbalance strategies compared (fraud is ~0.19% of training rows):
- "none": train on the data as is.
- "balanced": weight each class inversely to its frequency (class_weight).
- "undersample": keep every fraud, randomly drop legit rows to a fixed ratio.
SMOTE is not used: it creates synthetic frauds by interpolating between real
ones, which produces impossible rows here (e.g. half-drained accounts, fractional
hours or counts), and the trees already handle imbalance through weighting.
"""

from typing import Literal

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fraud_detection.config import SEED
from fraud_detection.features import FEATURE_COLUMNS

ImbalanceStrategy = Literal["none", "balanced", "undersample"]

# Features derived from the origin balance before the transaction. They carry
# the "drains the account" pattern that alone catches ~98% of PaySim frauds.
ORIGIN_BALANCE_FEATURES: list[str] = [
    "log_oldbalance_orig",
    "log_amount_to_balance",
    "drains_account",
    "orig_balance_zero",
]

FEATURE_SETS: dict[str, list[str]] = {
    "full": FEATURE_COLUMNS,
    "no_balance": [c for c in FEATURE_COLUMNS if c not in ORIGIN_BALANCE_FEATURES],
}

UNDERSAMPLE_RATIO: int = 10  # legit rows kept per fraud


class CalibratedModel:
    """A fitted model plus Platt scaling: a logistic regression on the logit of
    the model's score, fitted on the validation set.

    Platt scaling is strictly monotonic, so it changes the probabilities but not
    the ranking (PR-AUC and ROC-AUC are unchanged). With 2 parameters it cannot
    overfit 786 validation frauds, unlike isotonic regression.
    """

    def __init__(self, model: object, features: list[str]) -> None:
        self.model = model
        self.features = features
        self.platt = LogisticRegression(C=1e6, max_iter=1000)

    def raw_score(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[self.features])[:, 1]  # type: ignore[attr-defined]

    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit_calibration(self, X: pd.DataFrame, y: pd.Series) -> "CalibratedModel":
        self.platt.fit(self._logit(self.raw_score(X)), y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Calibrated fraud probability for each row (1-D array)."""
        return self.platt.predict_proba(self._logit(self.raw_score(X)))[:, 1]


def rule_score(df: pd.DataFrame) -> np.ndarray:
    """Rule baseline: flag every transaction that empties the origin account."""
    return df["drains_account"].to_numpy(dtype=float)


def undersample(
    X: pd.DataFrame, y: pd.Series, ratio: int = UNDERSAMPLE_RATIO, seed: int = SEED
) -> tuple[pd.DataFrame, pd.Series]:
    """Keep all frauds and ``ratio`` randomly chosen legit rows per fraud.

    The original row order (chronological) is preserved.
    """
    rng = np.random.default_rng(seed)
    fraud_idx = y.index[y == 1]
    legit_idx = y.index[y == 0]
    n_legit = min(len(legit_idx), ratio * len(fraud_idx))
    kept_legit = rng.choice(legit_idx, size=n_legit, replace=False)
    keep = X.index.isin(fraud_idx) | X.index.isin(kept_legit)
    return X.loc[keep], y.loc[keep]


def make_logreg(
    features: list[str], C: float = 1.0, class_weight: str | None = None
) -> Pipeline:
    """Logistic regression with the preprocessing a linear model needs.

    - hour is one-hot encoded: fraud risk vs hour is not linear (peaks at 3-6h).
    - Missing history values (new destinations) are imputed with the median and
      an explicit "was missing" indicator is added, so "no history" is not lost.
    - Numeric features are standardised so the L2 penalty treats them equally.
    """
    numeric = [c for c in features if c != "hour"]
    transformers = [
        (
            "num",
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                    ("scale", StandardScaler()),
                ]
            ),
            numeric,
        )
    ]
    if "hour" in features:
        transformers.append(
            ("hour", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["hour"])
        )
    return Pipeline(
        [
            ("prep", ColumnTransformer(transformers)),
            (
                "clf",
                LogisticRegression(
                    C=C, class_weight=class_weight, max_iter=2000, random_state=SEED
                ),
            ),
        ]
    )


LGBM_DEFAULTS: dict[str, float | int] = {
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 50,
    "subsample": 0.85,
    "subsample_freq": 1,
    "colsample_bytree": 0.85,
    "reg_lambda": 1.0,
}


def make_lgbm(params: dict | None = None, class_weight: str | None = None) -> lgb.LGBMClassifier:
    """LightGBM classifier. Handles missing values natively, so no imputation.

    ``n_estimators`` is a ceiling: the real number of trees is chosen by early
    stopping on the validation set.
    """
    return lgb.LGBMClassifier(
        n_estimators=3000,
        class_weight=class_weight,
        random_state=SEED,
        deterministic=True,
        force_row_wise=True,
        n_jobs=-1,
        verbose=-1,
        **{**LGBM_DEFAULTS, **(params or {})},
    )


def lgbm_search_space(n_configs: int, seed: int = SEED) -> list[dict[str, float | int]]:
    """Random hyperparameter configurations (reproducible with ``seed``)."""
    rng = np.random.default_rng(seed)
    grid = {
        "learning_rate": [0.02, 0.05, 0.1],
        "num_leaves": [15, 31, 63, 127],
        "min_child_samples": [20, 50, 100, 200],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "reg_lambda": [0.0, 1.0, 5.0, 10.0],
    }
    return [
        {name: values[rng.integers(len(values))] for name, values in grid.items()}
        for _ in range(n_configs)
    ]
