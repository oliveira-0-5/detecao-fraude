"""Calibration, cost-based threshold choice and the single final test evaluation.

Usage:
    uv run python -m fraud_detection.evaluate          # validation only
    uv run python -m fraud_detection.evaluate --final  # + test and drift, ONCE

Everything that is *chosen* (calibration, thresholds) is fitted on validation.
``--final`` then applies those frozen choices to the test set (and the drift
period) and refuses to run again once test results exist, so the test set
cannot be used to iterate on the model.

Note: the "Leitura dos resultados" paragraphs in reports/resultados.md were
written by hand after the single test run (they interpret the numbers); a
re-run regenerates the tables but not that commentary.
"""

import argparse
import json
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)

from fraud_detection.config import (
    COST_MISSED_FRAUD,
    COST_REVIEW,
    FEATURES_FILE,
    MAIN_MODEL,
    MODELS_DIR,
    REPORTS_DIR,
    SEED,
    SPLIT_STEPS,
    TARGET_COL,
)
from fraud_detection.evaluation import (
    bootstrap_pr_auc,
    cost_curve,
    recall_at_precision,
    threshold_metrics,
)
from fraud_detection.models import FEATURE_SETS, CalibratedModel, rule_score
from fraud_detection.plotting import COLOR_LEGIT, COLOR_NEUTRAL, save_fig, set_style

MODEL_NAMES: list[str] = ["lgbm_no_balance", "logreg_no_balance", "lgbm_full", "logreg_full"]
MODEL_LABELS: dict[str, str] = {
    "lgbm_no_balance": "LightGBM (sem saldo)",
    "logreg_no_balance": "Regressão logística (sem saldo)",
    "lgbm_full": "LightGBM (todas as features)",
    "logreg_full": "Regressão logística (todas as features)",
    "rule": "Regra: esvazia a conta",
}
MODEL_COLORS: dict[str, str] = {
    "lgbm_no_balance": COLOR_LEGIT,
    "logreg_no_balance": "#00b894",
    "lgbm_full": "#6a4ce2",
}
SENSITIVITY_MISSED_COSTS: list[float] = [100, 250, 500, 1000, 2500]
TEST_RESULTS_FILE = REPORTS_DIR / "test_metrics.json"


def days_in(split: str) -> float:
    first, last = SPLIT_STEPS[split]
    return (last - first + 1) / 24


def load(split: str) -> pd.DataFrame:
    return pd.read_parquet(FEATURES_FILE, filters=[("split", "==", split)])


def calibrate_models(val: pd.DataFrame) -> dict[str, CalibratedModel]:
    selection = json.loads((MODELS_DIR / "selection.json").read_text())
    models = {}
    for name in MODEL_NAMES:
        base = joblib.load(MODELS_DIR / f"{name}.joblib")
        model = CalibratedModel(base, FEATURE_SETS[selection[name]["feature_set"]])
        models[name] = model.fit_calibration(val, val[TARGET_COL])
        joblib.dump(models[name], MODELS_DIR / f"{name}_calibrated.joblib")
    return models


def scores_for(models: dict[str, CalibratedModel], df: pd.DataFrame) -> dict[str, np.ndarray]:
    out = {name: m.predict_proba(df) for name, m in models.items()}
    out["rule"] = rule_score(df)
    return out


def evaluate_split(
    y: pd.Series, scores: dict[str, np.ndarray], raw: dict[str, np.ndarray],
    thresholds: dict[str, float], split: str, n_boot: int,
) -> pd.DataFrame:
    rows = []
    for name, s in scores.items():
        m = threshold_metrics(y, s, thresholds[name], COST_REVIEW, COST_MISSED_FRAUD)
        low, high = bootstrap_pr_auc(y, s, n_boot=n_boot, seed=SEED)
        rows.append({
            "model": name,
            "pr_auc": average_precision_score(y, s),
            "pr_auc_low": low,
            "pr_auc_high": high,
            "roc_auc": roc_auc_score(y, s),
            "recall_at_p90": recall_at_precision(y, s, 0.9),
            "recall_at_p50": recall_at_precision(y, s, 0.5),
            "brier_raw": brier_score_loss(y, raw[name]) if name in raw else np.nan,
            "brier": brier_score_loss(y, s) if name in raw else np.nan,
            **m,
            "alerts_per_day": m["alerts"] / days_in(split),
            "cost_per_day": m["cost"] / days_in(split),
        })
    return pd.DataFrame(rows).set_index("model")


def sensitivity(
    y_val: pd.Series, s_val: np.ndarray, y_eval: pd.Series, s_eval: np.ndarray, split: str
) -> pd.DataFrame:
    """Threshold chosen on validation for several missed-fraud costs, applied to ``split``."""
    rows = []
    for c_missed in SENSITIVITY_MISSED_COSTS:
        thr = cost_curve(y_val, s_val, COST_REVIEW, c_missed).best_threshold
        m = threshold_metrics(y_eval, s_eval, thr, COST_REVIEW, c_missed)
        rows.append({"cost_missed": c_missed, "ratio": c_missed / COST_REVIEW,
                     "threshold": thr, "precision": m["precision"], "recall": m["recall"],
                     "alerts_per_day": m["alerts"] / days_in(split),
                     "cost_per_day": m["cost"] / days_in(split)})
    return pd.DataFrame(rows)


# --- Figures ----------------------------------------------------------------


def plot_cost_curve(y_val: pd.Series, s_val: np.ndarray, chosen: float) -> None:
    curve = cost_curve(y_val, s_val, COST_REVIEW, COST_MISSED_FRAUD)
    finite = np.isfinite(curve.thresholds) & (curve.thresholds > 1e-5)
    per_day = curve.costs / days_in("val")
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(curve.thresholds[finite], per_day[finite], color=COLOR_LEGIT)
    ax.set_xscale("log")
    ax.axvline(chosen, color=COLOR_NEUTRAL, linestyle="--", linewidth=1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}".replace(",", " "))
    ax.annotate(f"limiar escolhido = {chosen:.4f}\n"
                f"custo = {per_day.min():,.0f} €/dia".replace(",", " "),
                xy=(chosen, per_day.min()), xytext=(10, 40), textcoords="offset points",
                color="#191919", arrowprops={"arrowstyle": "-", "color": COLOR_NEUTRAL})
    never = per_day[0]
    ax.axhline(never, color=COLOR_NEUTRAL, linewidth=1, linestyle=":")
    ax.text(curve.thresholds[finite].min(), never, "  nunca alertar", va="bottom",
            color="#666666")
    ax.set_title(f"Custo total por dia vs limiar (validação, {MODEL_LABELS[MAIN_MODEL]})")
    ax.set_xlabel("Limiar sobre a probabilidade calibrada (escala log)")
    ax.set_ylabel("€ por dia")
    ax.set_ylim(0, never * 1.6)
    save_fig(fig, "07_custo_vs_limiar")
    plt.close(fig)


def plot_pr_curves(y: pd.Series, scores: dict[str, np.ndarray], split_label: str) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for name, color in MODEL_COLORS.items():
        p, r, _ = precision_recall_curve(y, scores[name])
        ap = average_precision_score(y, scores[name])
        ax.plot(r, p, color=color, label=f"{MODEL_LABELS[name]} · PR-AUC {ap:.3f}")
    rm = threshold_metrics(y, scores["rule"], 1.0, COST_REVIEW, COST_MISSED_FRAUD)
    ax.scatter([rm["recall"]], [rm["precision"]], s=60, color=COLOR_NEUTRAL, zorder=3,
               edgecolor="white", linewidth=2, label=MODEL_LABELS["rule"])
    ax.axhline(y.mean(), color=COLOR_NEUTRAL, linestyle=":", linewidth=1)
    ax.text(0.01, y.mean() * 1.5, f"aleatório (prevalência {y.mean():.2%})", color="#666666")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("Recall (fraudes apanhadas)")
    ax.set_ylabel("Precisão (alertas que são fraude)")
    ax.set_title(f"Curvas precisão-recall ({split_label})")
    ax.legend(loc="center right", fontsize=9)
    save_fig(fig, f"06_curvas_pr_{'teste' if split_label == 'teste' else 'validacao'}")
    plt.close(fig)


def plot_calibration(y: pd.Series, raw: np.ndarray, calibrated: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5))
    lims = [1e-5, 1]
    ax.plot(lims, lims, color="#cccccc", linewidth=1)
    ax.text(2e-5, 4e-5, "calibração perfeita", color="#666666", rotation=38)
    for s, label, color in [(raw, "Antes (LightGBM)", COLOR_NEUTRAL),
                            (calibrated, "Depois (Platt scaling)", COLOR_LEGIT)]:
        frac, mean_pred = calibration_curve(y, s, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, np.maximum(frac, 1e-5), marker="o", markersize=5, color=color,
                label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Probabilidade prevista (média do grupo)")
    ax.set_ylabel("Taxa de fraude observada")
    ax.set_title("Curva de calibração (teste, 10 grupos por quantil)")
    ax.legend(loc="upper left")
    save_fig(fig, "08_calibracao")
    plt.close(fig)


# --- Report -------------------------------------------------------------------


def fmt_table(df: pd.DataFrame) -> str:
    lines = [
        "| Modelo | PR-AUC [IC 95 %] | ROC-AUC | Recall @ P90 | Recall @ P50 | Limiar "
        "| Precisão | Recall | Alertas/dia | Custo/dia | Brier |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in df.iterrows():
        brier = "—" if np.isnan(r.brier) else f"{r.brier:.5f}"
        lines.append(
            f"| {MODEL_LABELS[name]} | {r.pr_auc:.3f} [{r.pr_auc_low:.3f}–{r.pr_auc_high:.3f}] "
            f"| {r.roc_auc:.3f} | {r.recall_at_p90:.1%} | {r.recall_at_p50:.1%} "
            f"| {r.threshold:.3f} | {r.precision:.1%} | {r.recall:.1%} "
            f"| {r.alerts_per_day:,.0f} | {r.cost_per_day:,.0f} € | {brier} |"
        )
    return "\n".join(lines)


def fmt_sensitivity(df: pd.DataFrame) -> str:
    lines = ["| Custo fraude não detetada | Rácio vs revisão | Limiar (validação) "
             "| Precisão | Recall | Alertas/dia | Custo/dia |",
             "|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        lines.append(f"| {r.cost_missed:,.0f} € | {r.ratio:.0f}:1 | {r.threshold:.4f} "
                     f"| {r.precision:.1%} | {r.recall:.1%} | {r.alerts_per_day:,.0f} "
                     f"| {r.cost_per_day:,.0f} € |")
    return "\n".join(lines)


def write_report(results: dict[str, Any]) -> None:
    test, val, drift = results["test"], results["val"], results["drift"]
    main = test.loc[MAIN_MODEL]
    never_cost = results["test_frauds"] * COST_MISSED_FRAUD / days_in("test")
    text = f"""# Resultados

> Dados sintéticos (PaySim). Demonstração técnica. Gerado por
> `python -m fraud_detection.evaluate --final` — o conjunto de teste foi avaliado **uma única vez**.

## Pressupostos de custo

- **Rever um alerta:** {COST_REVIEW:.0f} € (≈ 10 minutos de um analista a ≈ 30 €/hora). Todos os alertas são revistos, verdadeiros ou falsos.
- **Fraude não detetada:** {COST_MISSED_FRAUD:.0f} € (valor fixo; os montantes do PaySim são sintéticos e inflacionados, por isso não uso o montante da transação).
- **Custo total** = {COST_REVIEW:.0f} € × alertas + {COST_MISSED_FRAUD:.0f} € × fraudes não detetadas. O limiar de cada modelo é o que **minimiza este custo na validação**; é depois aplicado sem alterações ao teste.
- Com probabilidades calibradas, a teoria dá o limiar ótimo diretamente: alertar quando *p* × {COST_MISSED_FRAUD:.0f} > {COST_REVIEW:.0f}, ou seja, *p* > {COST_REVIEW / COST_MISSED_FRAUD:.3f}. O limiar empírico do modelo principal na validação foi **{results['thresholds'][MAIN_MODEL]:.3f}**.

## Teste (dias 14–16, {results['test_rows']:,} transações, {results['test_frauds']} fraudes)

{fmt_table(test)}

*Recall @ P90*: fração das fraudes apanhadas mantendo pelo menos 90 % de precisão (idem P50). *Brier*: erro quadrático médio das probabilidades calibradas (menor é melhor). Sem modelo (nunca alertar), o custo seria **{never_cost:,.0f} €/dia**.

**Modelo principal: {MODEL_LABELS[MAIN_MODEL]}.** Apanha **{main.recall:.0%}** das fraudes com **{main.precision:.0%}** de precisão, com ~{main.alerts_per_day:,.0f} alertas por dia, e reduz o custo para **{main.cost_per_day:,.0f} €/dia** ({1 - main.cost_per_day / never_cost:.0%} menos do que não fazer nada).

![Curvas PR](figures/06_curvas_pr_teste.png)

## Validação (referência — usada para escolher limiar e calibração)

{fmt_table(val)}

![Custo vs limiar](figures/07_custo_vs_limiar.png)

## Sensibilidade aos pressupostos de custo (modelo principal, teste)

O limiar é re-escolhido na validação para cada custo de fraude não detetada; o custo de revisão fica em {COST_REVIEW:.0f} €.

{fmt_sensitivity(results['sensitivity'])}

## Calibração

![Calibração](figures/08_calibracao.png)

Brier do modelo principal no teste, antes → depois da calibração: {main.brier_raw:.5f} → {main.brier:.5f}.

- O LightGBM **sobrestimava** o risco (treinado com 0,19 % de fraude, avaliado com ~0,15 %). O Platt scaling (uma sigmoide sobre a pontuação, ajustada na validação) corrige a zona de risco baixo, onde estão 99 % das transações: aí a probabilidade média passa a coincidir com a taxa observada.
- No **topo** da escala, a sigmoide comprime demais: transações com probabilidade calibrada > 0,5 são fraude em ~98 % dos casos, mas o modelo diz ~0,73. Como o Brier é dominado por esses poucos casos, **no global não melhora**.
- O Platt é monótono: **não altera a ordenação**, por isso PR-AUC, ROC-AUC e o limiar escolhido por custo não são afetados. A probabilidade mostrada no dashboard deve ler-se como "pelo menos X %" no topo da fila.
- **Não troquei o método depois de ver o teste** (isso seria usar o teste para escolher). Próximo passo: comparar Platt, isotónica e *beta calibration* num conjunto de calibração separado.

## Teste de stress ao drift (dias 17–30, nunca usados para treino nem afinação)

O volume de transações legítimas cai quase a zero e a taxa de fraude sobe para {results['drift_rate']:.1%}. Mesmos modelos e limiares:

{fmt_table(drift.loc[[MAIN_MODEL, 'lgbm_full', 'rule']])}

A PR-AUC depende da prevalência: com mais fraude, a precisão sobe para qualquer modelo, por isso estes números **não são comparáveis** diretamente com os do teste. O mais relevante é o **recall** no mesmo limiar, que mede se o modelo continua a reconhecer as fraudes quando a distribuição muda.
"""
    (REPORTS_DIR / "resultados.md").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true", help="evaluate on test (once)")
    args = parser.parse_args()

    if args.final and TEST_RESULTS_FILE.exists():
        raise SystemExit(
            f"{TEST_RESULTS_FILE} already exists: the test set was already evaluated. "
            "Delete it only if you are deliberately re-running the whole study."
        )

    set_style()
    val = load("val")
    models = calibrate_models(val)
    y_val = val[TARGET_COL]
    s_val = scores_for(models, val)
    raw_val = {n: m.raw_score(val) for n, m in models.items()}

    thresholds = {
        name: cost_curve(y_val, s, COST_REVIEW, COST_MISSED_FRAUD).best_threshold
        for name, s in s_val.items()
    }
    val_table = evaluate_split(y_val, s_val, raw_val, thresholds, "val", n_boot=100)
    print("VALIDATION\n", val_table.round(4).to_string())

    (MODELS_DIR / "threshold.json").write_text(json.dumps({
        "model": MAIN_MODEL,
        "threshold": thresholds[MAIN_MODEL],
        "cost_review": COST_REVIEW,
        "cost_missed_fraud": COST_MISSED_FRAUD,
        "theoretical_threshold": COST_REVIEW / COST_MISSED_FRAUD,
    }, indent=2))
    plot_cost_curve(y_val, s_val[MAIN_MODEL], thresholds[MAIN_MODEL])
    plot_pr_curves(y_val, s_val, "validação")

    if not args.final:
        print("\nValidation only. Run with --final to evaluate the test set (once).")
        return

    test, drift = load("test"), load("drift")
    s_test, s_drift = scores_for(models, test), scores_for(models, drift)
    raw_test = {n: m.raw_score(test) for n, m in models.items()}
    raw_drift = {n: m.raw_score(drift) for n, m in models.items()}
    test_table = evaluate_split(test[TARGET_COL], s_test, raw_test, thresholds, "test", 200)
    drift_table = evaluate_split(drift[TARGET_COL], s_drift, raw_drift, thresholds, "drift", 100)
    print("TEST\n", test_table.round(4).to_string())
    print("DRIFT\n", drift_table.round(4).to_string())

    plot_pr_curves(test[TARGET_COL], s_test, "teste")
    plot_calibration(test[TARGET_COL], raw_test[MAIN_MODEL], s_test[MAIN_MODEL])

    results = {
        "val": val_table, "test": test_table, "drift": drift_table,
        "thresholds": thresholds,
        "sensitivity": sensitivity(y_val, s_val[MAIN_MODEL], test[TARGET_COL],
                                   s_test[MAIN_MODEL], "test"),
        "test_rows": len(test), "test_frauds": int(test[TARGET_COL].sum()),
        "drift_rate": drift[TARGET_COL].mean(),
    }
    write_report(results)
    TEST_RESULTS_FILE.write_text(json.dumps({
        "test": test_table.reset_index().to_dict(orient="records"),
        "drift": drift_table.reset_index().to_dict(orient="records"),
        "thresholds": thresholds,
    }, indent=2, default=float))
    print(f"\nWrote {REPORTS_DIR / 'resultados.md'}")


if __name__ == "__main__":
    main()
