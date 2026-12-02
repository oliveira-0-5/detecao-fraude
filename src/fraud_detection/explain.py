"""SHAP explanations of the LightGBM model.

SHAP values are computed on the LightGBM *raw* score (log-odds). For each
transaction: base value + sum(SHAP values) = model log-odds. A positive SHAP
value pushes the transaction towards fraud, a negative one away from it.
The Platt calibration applied afterwards is monotonic, so it never changes the
direction or the ranking of these contributions.

Turning SHAP values into sentences lives in ``reasons.py`` (no shap import),
so the dashboard can reuse it with precomputed values.
"""

import warnings

import numpy as np
import pandas as pd
import shap

from fraud_detection.reasons import MIN_ABS_SHAP, Reason, top_reasons


class FraudExplainer:
    """Wraps a fitted LightGBM model and a SHAP TreeExplainer."""

    def __init__(self, model: object, features: list[str]) -> None:
        self.features = features
        self.explainer = shap.TreeExplainer(model)
        expected = np.ravel(self.explainer.expected_value)
        self.base_value = float(expected[-1])

    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        """SHAP values (n_rows x n_features) in log-odds of the fraud class."""
        with warnings.catch_warnings():
            # Informational notice about the output format; both formats handled below.
            warnings.filterwarnings("ignore", message="LightGBM binary classifier")
            values = self.explainer.shap_values(X[self.features])
        if isinstance(values, list):  # older SHAP: one array per class
            values = values[-1]
        return np.asarray(values)

    def reasons(
        self, row: pd.Series, shap_row: np.ndarray, top_k: int = 5,
        only_increasing: bool = True, min_abs: float = MIN_ABS_SHAP,
    ) -> list[Reason]:
        """Top contributions for one transaction (see ``reasons.top_reasons``)."""
        return top_reasons(self.features, row, shap_row, top_k, only_increasing, min_abs)
