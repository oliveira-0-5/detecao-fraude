"""Global and local SHAP explanations of the main model, on the test period.

The model and threshold are frozen at this point; explanations do not change
them, so using test transactions as illustrations is safe.

Usage:
    uv run python -m fraud_detection.explain_report
"""

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from fraud_detection.config import FEATURES_FILE, MAIN_MODEL, MODELS_DIR, REPORTS_DIR, SEED
from fraud_detection.explain import FraudExplainer
from fraud_detection.models import CalibratedModel
from fraud_detection.plotting import COLOR_LEGIT, save_fig, set_style
from fraud_detection.reasons import FEATURE_LABELS_PT, fmt_number, fmt_percent

GLOBAL_SAMPLE: int = 20_000


def plot_global_importance(sv: np.ndarray, features: list[str]) -> pd.Series:
    importance = pd.Series(np.abs(sv).mean(axis=0), index=features).sort_values()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh([FEATURE_LABELS_PT[f] for f in importance.index], importance, color=COLOR_LEGIT,
            height=0.6)
    for y, v in enumerate(importance):
        ax.text(v, y, f"  {v:.2f}", va="center", color="#666666")
    ax.set_xlim(0, importance.max() * 1.2)
    ax.grid(axis="y", visible=False)
    ax.set_title("Importância global das features (média de |SHAP|, teste)")
    ax.set_xlabel("Impacto médio na pontuação (log-odds)")
    save_fig(fig, "09_shap_importancia_global")
    plt.close(fig)
    return importance.sort_values(ascending=False)


def plot_beeswarm(sv: np.ndarray, X: pd.DataFrame, features: list[str], base: float) -> None:
    explanation = shap.Explanation(
        values=sv, base_values=np.full(len(sv), base), data=X[features].to_numpy(),
        feature_names=[FEATURE_LABELS_PT[f] for f in features],
    )
    shap.plots.beeswarm(explanation, show=False, max_display=len(features))
    fig = plt.gcf()
    fig.set_size_inches(9, 4.5)
    plt.title("Efeito de cada feature por transação (SHAP, teste)", loc="left")
    fig.axes[0].set_xlabel("Valor SHAP (impacto na pontuação, log-odds) · cinzento = sem histórico")
    fig.axes[-1].set_ylabel("Valor da feature (azul = baixo, vermelho = alto)")
    save_fig(fig, "10_shap_beeswarm")
    plt.close(fig)


def plot_waterfall(sv_row: np.ndarray, row: pd.Series, features: list[str], base: float) -> None:
    explanation = shap.Explanation(
        values=sv_row, base_values=base, data=row[features].to_numpy(dtype=float),
        feature_names=[FEATURE_LABELS_PT[f] for f in features],
    )
    shap.plots.waterfall(explanation, show=False, max_display=len(features))
    fig = plt.gcf()
    fig.set_size_inches(9, 4.5)
    plt.title("Explicação local de um alerta (log-odds)", loc="left")
    save_fig(fig, "11_shap_exemplo_local")
    plt.close(fig)


def pick_examples(df: pd.DataFrame, threshold: float) -> dict[str, int]:
    """Three illustrative alerts: clearest catch, borderline catch, false alarm."""
    alerts = df[df["score"] >= threshold]
    tp = alerts[alerts["isFraud"] == 1]
    fp = alerts[alerts["isFraud"] == 0]
    return {
        "Fraude com a pontuação mais alta": int(tp["score"].idxmax()),
        "Fraude apanhada perto do limiar": int((tp["score"] - threshold).abs().idxmin()),
        "Falso alerta com a pontuação mais alta": int(fp["score"].idxmax()),
    }


def main() -> None:
    set_style()
    test = pd.read_parquet(FEATURES_FILE, filters=[("split", "==", "test")])
    calibrated: CalibratedModel = joblib.load(MODELS_DIR / f"{MAIN_MODEL}_calibrated.joblib")
    threshold = json.loads((MODELS_DIR / "threshold.json").read_text())["threshold"]
    features = calibrated.features
    explainer = FraudExplainer(calibrated.model, features)

    sample = test.sample(GLOBAL_SAMPLE, random_state=SEED)
    sv_sample = explainer.shap_values(sample)
    importance = plot_global_importance(sv_sample, features)
    plot_beeswarm(sv_sample, sample, features, explainer.base_value)

    test["score"] = calibrated.predict_proba(test)
    examples = pick_examples(test, threshold)
    rows = test.loc[list(examples.values())]
    sv_rows = explainer.shap_values(rows)
    plot_waterfall(sv_rows[0], rows.iloc[0], features, explainer.base_value)

    lines = [
        "# Explicabilidade (SHAP)",
        "",
        "> Dados sintéticos (PaySim). Demonstração técnica. Gerado por "
        "`python -m fraud_detection.explain_report`.",
        "",
        f"Modelo: LightGBM sem features de saldo. Limiar de alerta: {threshold:.4f} "
        "(probabilidade calibrada).",
        "",
        "## Importância global",
        "",
        f"Média do valor absoluto do SHAP em {GLOBAL_SAMPLE:,} transações aleatórias do teste "
        "(log-odds):".replace(",", " "),
        "",
        "| Feature | Média de \\|SHAP\\| |",
        "|---|---|",
        *[f"| {FEATURE_LABELS_PT[f]} | {v:.3f} |" for f, v in importance.items()],
        "",
        "**Como ler:** o modelo baseia-se sobretudo no comportamento da conta de destino "
        "(quão invulgar é o montante para esse destino e há quanto tempo recebeu dinheiro), "
        "no tipo de transação, no montante e na hora. Nota: *Atividade do destino (24h)* tem "
        "importância 0 não por falta de informação, mas por ser **redundante** — \"0 receções "
        "em 24h\" equivale a \"última receção há mais de 24h\", e o LightGBM escolheu sempre "
        "*Horas desde a última receção*. Importância SHAP mede o que o modelo **usa**, não o "
        "valor de cada feature isolada. Candidata a remoção numa próxima iteração.",
        "",
        "![Importância global](figures/09_shap_importancia_global.png)",
        "",
        "![Beeswarm](figures/10_shap_beeswarm.png)",
        "",
        "## Explicações locais: três alertas do teste",
        "",
    ]
    for (title, idx), sv_row in zip(examples.items(), sv_rows, strict=True):
        row = test.loc[idx]
        verdict = "fraude" if row["isFraud"] == 1 else "legítima"
        lines += [
            f"### {title}",
            "",
            f"{row['type']} de {fmt_number(row['amount'], 2)} às {int(row['hour'])}h "
            f"(step {int(row['step'])}) · **probabilidade de fraude: "
            f"{fmt_percent(row['score'])}** · "
            f"na realidade: {verdict}",
            "",
            "**Porque foi assinalada:**",
            "",
            *[f"{i}. {r.text} (+{r.shap_value:.2f})"
              for i, r in enumerate(explainer.reasons(row, sv_row, top_k=5), 1)],
            "",
        ]
        reducing = [r for r in explainer.reasons(row, sv_row, top_k=len(features),
                                                 only_increasing=False)
                    if not r.increases_risk][:2]
        if reducing:
            lines += ["**O que reduziu o risco:**", "",
                      *[f"- {r.text} ({r.shap_value:.2f})" for r in reducing], ""]
    lines += ["![Exemplo local](figures/11_shap_exemplo_local.png)", ""]
    (REPORTS_DIR / "explicabilidade.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
