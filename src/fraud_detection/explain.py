"""SHAP explanations and plain-language (Portuguese) reasons for each alert.

SHAP values are computed on the LightGBM *raw* score (log-odds). For each
transaction: base value + sum(SHAP values) = model log-odds. A positive SHAP
value pushes the transaction towards fraud, a negative one away from it.
The Platt calibration applied afterwards is monotonic, so it never changes the
direction or the ranking of these contributions.

The text of each reason is built from the *feature value* (what is true about
the transaction) and the *sign* of its SHAP value (whether that fact raised or
lowered the risk), so the sentence is always consistent with the model.
"""

import math
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap

FEATURE_LABELS_PT: dict[str, str] = {
    "is_transfer": "Tipo de transação",
    "hour": "Hora do dia",
    "log_amount": "Montante",
    "dest_prev_count": "Histórico do destino",
    "dest_count_24h": "Atividade do destino (24h)",
    "dest_hours_since_last": "Horas desde a última receção do destino",
    "log_amount_vs_dest_mean": "Montante vs. média do destino",
    # Origin-balance features (only in the "full" model)
    "log_oldbalance_orig": "Saldo da conta de origem",
    "log_amount_to_balance": "Montante vs. saldo de origem",
    "drains_account": "Esvazia a conta",
    "orig_balance_zero": "Saldo de origem a zero",
}

NIGHT_HOURS: range = range(0, 7)  # 00:00-06:59, little legitimate activity (EDA)
MIN_ABS_SHAP: float = 0.01  # contributions below this are not worth showing


@dataclass(frozen=True)
class Reason:
    feature: str
    shap_value: float
    text: str

    @property
    def increases_risk(self) -> bool:
        return self.shap_value > 0


def fmt_number(x: float, decimals: int = 0) -> str:
    """Portuguese number formatting: space as thousands separator, comma decimal."""
    s = f"{x:,.{decimals}f}"
    return s.replace(",", " ").replace(".", ",")


def fmt_percent(p: float, decimals: int = 1) -> str:
    """Probability as a Portuguese percentage, e.g. 0.967 -> '96,7 %'."""
    return f"{fmt_number(100 * p, decimals)} %"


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
        """Top contributions for one transaction, as plain-language reasons.

        Args:
            row: The transaction (features and raw metadata such as ``amount``).
            shap_row: SHAP values for this row, aligned with ``self.features``.
            top_k: Maximum number of reasons.
            only_increasing: If True, only factors that *raise* the risk (the
                "why was this flagged" view); otherwise the largest in absolute value.
            min_abs: Contributions smaller than this (in log-odds) are noise and
                are never shown as reasons.
        """
        order = np.argsort(-shap_row if only_increasing else -np.abs(shap_row))
        out = []
        for i in order:
            value = float(shap_row[i])
            if abs(value) < min_abs or (only_increasing and value <= 0):
                continue
            feature = self.features[i]
            out.append(Reason(feature, value, describe(feature, row, value > 0)))
            if len(out) == top_k:
                break
        return out


def describe(feature: str, row: pd.Series, increases: bool) -> str:
    """One sentence, in Portuguese, about this feature for this transaction."""
    v = row[feature]
    if feature == "is_transfer":
        return ("Transferência para outra conta (TRANSFER)" if v == 1
                else "Levantamento de dinheiro (CASH_OUT)")

    if feature == "hour":
        hour = int(v)
        if hour in NIGHT_HOURS:
            return f"Feita de madrugada ({hour}h), quando há pouca atividade legítima"
        return f"Feita às {hour}h, em horário de atividade normal"

    if feature == "log_amount":
        amount = fmt_number(row["amount"], 2)
        return (f"Montante elevado ({amount})" if increases
                else f"Montante dentro do habitual ({amount})")

    if feature == "dest_prev_count":
        n = int(v)
        if n == 0:
            return "Conta de destino sem histórico: nunca recebeu transações"
        if increases:
            return f"Conta de destino com pouco histórico ({n} transações anteriores)"
        return f"Conta de destino com histórico estabelecido ({n} transações anteriores)"

    if feature == "dest_count_24h":
        n = int(v)
        if n == 0:
            return "Conta de destino sem atividade nas últimas 24 horas"
        plural = "transação" if n == 1 else "transações"
        return f"Conta de destino recebeu {n} {plural} nas últimas 24 horas"

    if feature == "dest_hours_since_last":
        if _missing(v):
            return "Primeira transação recebida por esta conta de destino"
        return f"A conta de destino recebeu dinheiro pela última vez há {fmt_number(v)} horas"

    if feature == "log_amount_vs_dest_mean":
        if _missing(v):
            return "Sem montantes anteriores no destino para comparar"
        ratio = math.exp(v)  # ~ amount / previous mean amount received
        if ratio >= 1.5:
            return (f"Montante {fmt_number(ratio, 1)}× acima da média que esta conta "
                    "de destino costuma receber")
        if ratio <= 1 / 1.5:
            return (f"Montante {fmt_number(1 / ratio, 1)}× abaixo da média que esta conta "
                    "de destino costuma receber")
        return "Montante semelhante ao que esta conta de destino costuma receber"

    if feature == "drains_account":
        return ("Transfere a totalidade do saldo da conta de origem" if v == 1
                else "Não esvazia a conta de origem")
    if feature == "orig_balance_zero":
        return "Conta de origem com saldo zero" if v == 1 else "Conta de origem com saldo"
    if feature == "log_oldbalance_orig":
        return f"Saldo da conta de origem: {fmt_number(row['oldbalanceOrg'], 2)}"
    if feature == "log_amount_to_balance":
        return "Relação entre o montante e o saldo da conta de origem"

    return FEATURE_LABELS_PT.get(feature, feature)


def _missing(v: object) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or pd.isna(v)
