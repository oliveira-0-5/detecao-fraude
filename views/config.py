"""System configuration: review capacity -> frauds caught, false alarms and cost."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from fraud_detection.dashboard import summarize_threshold, threshold_curve
from fraud_detection.reasons import fmt_number, fmt_percent
from views.common import COLOR_LINE, capacity_setup, current_threshold, load_data, page_header

state = st.session_state
scores, queue, meta = load_data()
optimal_capacity, default_capacity, options = capacity_setup()
all_scores = scores["score"].to_numpy()
all_labels = scores["isFraud"].to_numpy()


@st.cache_data
def curve(cost_review: float, cost_missed: float) -> pd.DataFrame:
    thresholds = np.geomspace(meta["min_threshold"], 0.97, 200)
    c = threshold_curve(all_scores, all_labels, thresholds, meta["test_days"],
                        cost_review, cost_missed)
    return c[c["alerts_per_day"] >= 1]


def copy_widget(widget_key: str, state_key: str) -> None:
    state[state_key] = state[widget_key]


def use_optimum() -> None:
    state.capacity = default_capacity


def money(x: float) -> str:
    return f"{fmt_number(x)} €"


# Widgets read their initial value from these keys (set before the widgets exist).
state._capacity = state.capacity
state._cost_review = state.cost_review
state._cost_missed = state.cost_missed

page_header(
    "Configuração do sistema",
    "Quantos alertas consegue a equipa rever por dia? Mais alertas apanham mais fraudes, "
    "mas dão mais trabalho e mais falsos alarmes. O ponto marcado com ★ é o que minimiza o "
    "custo total.",
)
st.write("")

s1, s2 = st.columns([5, 1.4], vertical_alignment="bottom")
s1.select_slider(
    "Alertas que a equipa consegue rever por dia", options=options, key="_capacity",
    on_change=copy_widget, args=("_capacity", "capacity"),
    format_func=lambda v: f"{fmt_number(v)} ★" if v == default_capacity else fmt_number(v),
)
s2.button("Usar o ponto ótimo", icon=":material/star:", on_click=use_optimum, width="stretch")

threshold = current_threshold()
summary = summarize_threshold(all_scores, all_labels, threshold, meta["test_days"],
                              state.cost_review, state.cost_missed)
saving = 1 - summary.cost_per_day / summary.cost_no_model_per_day

m1, m2, m3 = st.columns(3)
m1.metric("Fraudes apanhadas", fmt_percent(summary.recall, 0), border=True,
          help=f"{summary.frauds_caught} de {summary.total_frauds} fraudes dos 3 dias de teste.")
m2.metric("Alertas que são mesmo fraude",
          "—" if not summary.frauds_caught else f"1 em {fmt_number(1 / summary.precision)}",
          border=True, help=f"Precisão: {fmt_percent(summary.precision, 1)}.")
m3.metric("Custo estimado por dia", money(summary.cost_per_day), border=True,
          delta=f"-{fmt_percent(saving, 0)} vs. sem sistema", delta_color="inverse",
          help=f"Sem sistema (nenhum alerta): {money(summary.cost_no_model_per_day)} por dia.")

c = curve(state.cost_review, state.cost_missed)
PT_THOUSANDS = "replace(datum.label, /,/g, ' ')"  # 10,000 -> 10 000
x = alt.X("alerts_per_day:Q", scale=alt.Scale(type="log"),
          title="Alertas por dia (escala logarítmica)",
          axis=alt.Axis(values=[1, 10, 100, 1000, 10000], format=",.0f",
                        labelExpr=PT_THOUSANDS, grid=False))
mine = alt.Chart(pd.DataFrame({"x": [summary.alerts_per_day]})).mark_rule(
    color="#0f172a", strokeDash=[5, 4], strokeWidth=1.5).encode(x="x:Q")
best = alt.Chart(pd.DataFrame({"x": [optimal_capacity]})).mark_rule(
    color="#94a3b8", strokeDash=[2, 3]).encode(x="x:Q")

g1, g2 = st.columns(2, gap="large")
g1.altair_chart(
    (alt.Chart(c).mark_line(color=COLOR_LINE, strokeWidth=2.5).encode(
        x=x, y=alt.Y("recall:Q", title=None, axis=alt.Axis(format="%")),
        tooltip=[alt.Tooltip("alerts_per_day:Q", format=",.0f", title="Alertas por dia"),
                 alt.Tooltip("recall:Q", format=".0%", title="Fraudes apanhadas")])
     + best + mine).properties(title="Percentagem de fraudes apanhadas", height=280),
    width="stretch")
g2.altair_chart(
    (alt.Chart(c).mark_line(color=COLOR_LINE, strokeWidth=2.5).encode(
        x=x, y=alt.Y("cost_per_day:Q", title=None,
                     axis=alt.Axis(format=",.0f", labelExpr=PT_THOUSANDS)),
        tooltip=[alt.Tooltip("alerts_per_day:Q", format=",.0f", title="Alertas por dia"),
                 alt.Tooltip("cost_per_day:Q", format=",.0f", title="€ por dia")])
     + best + mine).properties(title="Custo total por dia (€)", height=280),
    width="stretch")
st.caption("Linha escura tracejada: a tua escolha. Linha cinzenta: ponto ótimo (★). "
           f"Detalhe técnico: a tua escolha equivale a alertar quando a probabilidade de fraude "
           f"é ≥ {fmt_percent(threshold, 2)}.")

with st.expander("Pressupostos de custo"):
    st.markdown(
        "Custo total = **custo de rever** cada alerta (verdadeiro ou falso) + **custo de cada "
        "fraude que escapa**. O ponto ótimo (★) foi escolhido com os valores por defeito, num "
        "período de dados separado (validação), antes de olhar para estes dias."
    )
    e1, e2 = st.columns(2)
    e1.number_input("Rever um alerta (€)", 0.0, 1000.0, step=1.0, key="_cost_review",
                    on_change=copy_widget, args=("_cost_review", "cost_review"),
                    help="Cerca de 10 minutos de um analista a cerca de 30 € por hora.")
    e2.number_input("Uma fraude não detetada (€)", 0.0, 1e6, step=50.0, key="_cost_missed",
                    on_change=copy_widget, args=("_cost_missed", "cost_missed"))
