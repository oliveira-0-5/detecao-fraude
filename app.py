"""Streamlit dashboard for fraud analysts: alert queue, explanations, threshold.

Reads only the small precomputed files in app_data/ (see
src/fraud_detection/export_app_data.py): no model, no shap at runtime.

Run locally:  uv run streamlit run app.py
"""

import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
# Make the package importable even when it is not pip-installed (e.g. on
# Streamlit Community Cloud, which only installs requirements.txt).
sys.path.insert(0, str(ROOT / "src"))

from fraud_detection.dashboard import (  # noqa: E402
    slider_options,
    summarize_threshold,
    threshold_curve,
    when_label,
)
from fraud_detection.reasons import (  # noqa: E402
    FEATURE_LABELS_PT,
    fmt_number,
    fmt_percent,
    top_reasons,
)

APP_DATA = ROOT / "app_data"
COLOR_UP = "#f47230"  # raises risk (same orange as "fraud" in the reports)
COLOR_DOWN = "#257de0"  # lowers risk (same blue as "legit")
QUEUE_DISPLAY_LIMIT = 500

st.set_page_config(page_title="Deteção de Fraude", page_icon="🔎", layout="wide")


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    scores = pd.read_parquet(APP_DATA / "scores.parquet")
    queue = pd.read_parquet(APP_DATA / "queue.parquet")
    meta = json.loads((APP_DATA / "meta.json").read_text(encoding="utf-8"))
    return scores, queue, meta


@st.cache_data
def curve(cost_review: float, cost_missed: float) -> pd.DataFrame:
    scores, _, meta = load_data()
    thresholds = np.geomspace(meta["min_threshold"], 0.95, 150)
    return threshold_curve(
        scores["score"].to_numpy(), scores["isFraud"].to_numpy(), thresholds,
        meta["test_days"], cost_review, cost_missed,
    )


def money(x: float) -> str:
    return f"{fmt_number(x)} €"


scores, queue, meta = load_data()
features: list[str] = meta["features"]

# --- Header ---------------------------------------------------------------------
st.title("🔎 Fila de alertas de fraude")
st.warning("**Dados sintéticos (PaySim). Demonstração técnica.** "
           "Não representa clientes nem transações reais.", icon="⚠️")
st.caption(
    f"Período de teste: dias 14–16 ({meta['test_days']:.0f} dias, "
    f"{fmt_number(len(scores))} transações TRANSFER/CASH_OUT, "
    f"{fmt_number(scores['isFraud'].sum())} fraudes). Modelo: LightGBM sem features de saldo "
    f"(PR-AUC no teste: {meta['test_pr_auc']:.2f}). Pontuação = probabilidade calibrada."
)

# --- Sidebar: threshold and costs -----------------------------------------------
with st.sidebar:
    st.header("Limiar de alerta")
    options = slider_options(meta["min_threshold"], 0.9, 60, include=meta["threshold"])
    threshold = st.select_slider(
        "Alertar quando a probabilidade de fraude for ≥",
        options=options,
        value=meta["threshold"],
        format_func=lambda v: fmt_percent(v, 2),
    )
    st.caption(
        f"Valor por defeito ({fmt_percent(meta['threshold'], 2)}): limiar que minimiza o "
        "custo total na **validação**, com os custos abaixo."
    )
    st.header("Pressupostos de custo")
    cost_review = st.number_input("Custo de rever um alerta (€)", 0.0, 1000.0,
                                  float(meta["cost_review"]), step=1.0)
    cost_missed = st.number_input("Custo de uma fraude não detetada (€)", 0.0, 1e6,
                                  float(meta["cost_missed_fraud"]), step=50.0)
    st.caption("Todos os alertas são revistos (verdadeiros ou falsos); cada fraude sem "
               "alerta custa o valor indicado.")

# --- KPIs -------------------------------------------------------------------------
summary = summarize_threshold(
    scores["score"].to_numpy(), scores["isFraud"].to_numpy(), threshold,
    meta["test_days"], cost_review, cost_missed,
)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Alertas por dia", fmt_number(summary.alerts_per_day), border=True,
          help="Transações com pontuação ≥ limiar, por dia.")
k2.metric("Fraudes apanhadas", fmt_percent(summary.recall, 0), border=True,
          help=f"{summary.frauds_caught} de {summary.total_frauds} fraudes do período (recall).")
k3.metric("Precisão dos alertas",
          "—" if np.isnan(summary.precision) else fmt_percent(summary.precision, 1),
          border=True, help="Fração dos alertas que são fraude.")
saving = 1 - summary.cost_per_day / summary.cost_no_model_per_day
k4.metric("Custo estimado por dia", money(summary.cost_per_day),
          delta=f"-{fmt_percent(saving, 0)} vs. sem modelo", delta_color="inverse",
          border=True,
          help=f"Sem modelo (nunca alertar): {money(summary.cost_no_model_per_day)} por dia.")

with st.expander("Como mudam os números com o limiar"):
    c = curve(cost_review, cost_missed)
    rule = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(
        color="#666666", strokeDash=[4, 4]).encode(x="t:Q")
    x = alt.X("threshold:Q", scale=alt.Scale(type="log"), title="Limiar (escala log)",
              axis=alt.Axis(format="%"))
    base = alt.Chart(c)
    left, right = st.columns(2)
    left.altair_chart(
        (base.mark_line(color=COLOR_DOWN, strokeWidth=2).encode(
            x=x, y=alt.Y("cost_per_day:Q", title="Custo por dia (€)"),
            tooltip=[alt.Tooltip("threshold:Q", format=".2%", title="Limiar"),
                     alt.Tooltip("cost_per_day:Q", format=",.0f", title="€/dia")])
         + rule).properties(title="Custo total por dia", height=260),
        width="stretch",
    )
    right.altair_chart(
        (base.mark_line(color=COLOR_UP, strokeWidth=2).encode(
            x=x, y=alt.Y("recall:Q", title="Fraudes apanhadas", axis=alt.Axis(format="%")),
            tooltip=[alt.Tooltip("threshold:Q", format=".2%", title="Limiar"),
                     alt.Tooltip("recall:Q", format=".1%", title="Recall"),
                     alt.Tooltip("alerts_per_day:Q", format=",.0f", title="Alertas/dia")])
         + rule).properties(title="Fraudes apanhadas (recall)", height=260),
        width="stretch",
    )

# --- Alert queue ------------------------------------------------------------------
alerts = queue[queue["score"] >= threshold].sort_values("score", ascending=False)
st.subheader(f"Fila de alertas ({fmt_number(len(alerts))} no período)")
if len(alerts) > QUEUE_DISPLAY_LIMIT:
    st.caption(f"A mostrar os {QUEUE_DISPLAY_LIMIT} alertas de maior risco. "
               "Clica numa linha para ver a explicação.")
else:
    st.caption("Clica numa linha para ver a explicação.")

shown = alerts.head(QUEUE_DISPLAY_LIMIT).reset_index(drop=True)
table = pd.DataFrame({
    "Risco": shown["score"],
    "Quando": shown["step"].map(when_label),
    "Tipo": shown["type"],
    "Montante": shown["amount"],
    "Conta de destino": shown["nameDest"],
    "Fraude (rótulo)": np.where(shown["isFraud"] == 1, "✔ fraude", "—"),
})
event = st.dataframe(
    table,
    hide_index=True,
    on_select="rerun",
    selection_mode="single-row",
    height=320,
    column_config={
        "Risco": st.column_config.ProgressColumn("Risco", format="percent", min_value=0,
                                                 max_value=1),
        "Montante": st.column_config.NumberColumn("Montante", format="localized"),
        "Fraude (rótulo)": st.column_config.TextColumn(
            "Fraude (rótulo)", help="Rótulo do dataset, mostrado só para avaliar a demo. "
                                    "Um analista real não o conheceria."),
    },
)

# --- Explanation of the selected alert --------------------------------------------
if shown.empty:
    st.info("Nenhum alerta com este limiar.")
    st.stop()

selected = event.selection.rows[0] if event.selection.rows else 0
tx = shown.iloc[selected]
shap_row = np.array([tx[f"shap_{f}"] for f in features], dtype=float)

st.subheader("Porque foi assinalada esta transação?")
info, why = st.columns([1, 1.6], gap="large")
with info:
    st.metric("Probabilidade de fraude", fmt_percent(tx["score"]))
    st.markdown(
        f"- **Quando:** {when_label(int(tx['step']))}\n"
        f"- **Tipo:** {tx['type']}\n"
        f"- **Montante:** {fmt_number(tx['amount'], 2)}\n"
        f"- **Origem:** `{tx['nameOrig']}`\n"
        f"- **Destino:** `{tx['nameDest']}`\n"
        f"- **Rótulo no dataset:** {'fraude' if tx['isFraud'] == 1 else 'legítima'}"
    )
    if tx["score"] > 0.5:
        st.caption("No topo da escala a calibração é conservadora: lê como "
                   "\"pelo menos\" esta probabilidade (ver reports/resultados.md).")

with why:
    up = top_reasons(features, tx, shap_row, top_k=5)
    down = [r for r in top_reasons(features, tx, shap_row, top_k=len(features),
                                   only_increasing=False) if not r.increases_risk][:2]
    st.markdown("**Razões principais:**")
    st.markdown("\n".join(f"{i}. {r.text}" for i, r in enumerate(up, 1))
                or "_Nenhum fator relevante aumentou o risco._")
    if down:
        st.markdown("**O que reduziu o risco:**")
        st.markdown("\n".join(f"- {r.text}" for r in down))

    contrib = pd.DataFrame({
        "Fator": [FEATURE_LABELS_PT[f] for f in features],
        "SHAP": shap_row,
    })
    contrib["Efeito"] = np.where(contrib["SHAP"] > 0, "Aumenta o risco", "Reduz o risco")
    st.altair_chart(
        alt.Chart(contrib).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("SHAP:Q", title="Contribuição para a pontuação (SHAP, log-odds)"),
            y=alt.Y("Fator:N", sort=alt.EncodingSortField("SHAP", op="sum", order="descending"),
                    title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)),
            color=alt.Color("Efeito:N", scale=alt.Scale(
                domain=["Aumenta o risco", "Reduz o risco"], range=[COLOR_UP, COLOR_DOWN]),
                legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Fator", alt.Tooltip("SHAP:Q", format="+.2f")],
        ).properties(height=alt.Step(30)),
        width="stretch",
    )
