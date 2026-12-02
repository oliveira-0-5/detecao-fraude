"""Streamlit dashboard for fraud analysts.

Three tabs:
- Rever alertas: the analyst's daily queue (left) and the selected alert with
  its plain-language reasons (right). Deciding reveals the true label.
- Configurar sistema: how many alerts the team can review per day, and what
  that means in frauds caught and cost. The probability threshold is derived.
- Como funciona: short explanation of data, model and limitations.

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
# Make the package importable even when it is not pip-installed.
sys.path.insert(0, str(ROOT / "src"))

from fraud_detection.dashboard import (  # noqa: E402
    capacity_for_threshold,
    capacity_options,
    risk_level,
    strength_label,
    summarize_threshold,
    threshold_curve,
    threshold_for_capacity,
    when_label,
)
from fraud_detection.reasons import (  # noqa: E402
    FEATURE_LABELS_PT,
    NIGHT_HOURS,
    fmt_number,
    fmt_percent,
    top_reasons,
)

APP_DATA = ROOT / "app_data"
REPO_URL = "https://github.com/oliveira-0-5/detecao-fraude"
COLOR_UP = "#f47230"  # raises risk / fraud
COLOR_DOWN = "#257de0"  # lowers risk / legit
PAGE_SIZE = 30
DAYS = {14: (337, 360), 15: (361, 384), 16: (385, 408)}
RISK_DOT = {"Alto": "🔴", "Médio": "🟠", "Baixo": "⚪"}
RISK_BADGE = {"Alto": "red", "Médio": "orange", "Baixo": "gray"}

st.set_page_config(page_title="Deteção de fraude", page_icon="🔎", layout="wide",
                   initial_sidebar_state="collapsed")


# --- Data ---------------------------------------------------------------------------------
@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    scores = pd.read_parquet(APP_DATA / "scores.parquet")
    queue = pd.read_parquet(APP_DATA / "queue.parquet")
    queue["level"] = queue["score"].map(risk_level)
    meta = json.loads((APP_DATA / "meta.json").read_text(encoding="utf-8"))
    return scores, queue, meta


@st.cache_data
def curve(cost_review: float, cost_missed: float) -> pd.DataFrame:
    scores, _, meta = load_data()
    thresholds = np.geomspace(meta["min_threshold"], 0.97, 200)
    return threshold_curve(scores["score"].to_numpy(), scores["isFraud"].to_numpy(),
                           thresholds, meta["test_days"], cost_review, cost_missed)


def money(x: float) -> str:
    return f"{fmt_number(x)} €"


def reason_icon(feature: str, row: pd.Series) -> str:
    if feature == "hour":
        return "🌙" if int(row["hour"]) in NIGHT_HOURS else "🕐"
    return {"log_amount": "💰", "is_transfer": "🔁", "dest_prev_count": "🆕",
            "dest_count_24h": "📥", "dest_hours_since_last": "⏱️",
            "log_amount_vs_dest_mean": "📈"}.get(feature, "•")


scores, queue, meta = load_data()
features: list[str] = meta["features"]
all_scores = scores["score"].to_numpy()
all_labels = scores["isFraud"].to_numpy()
days = meta["test_days"]

optimal_capacity = capacity_for_threshold(all_scores, meta["threshold"], days)
default_capacity = int(round(optimal_capacity, -1))
options = capacity_options(optimal_capacity, len(queue) / days)

# --- Shared state ---------------------------------------------------------------------------
state = st.session_state
state.setdefault("capacity", default_capacity)
state.setdefault("cost_review", float(meta["cost_review"]))
state.setdefault("cost_missed", float(meta["cost_missed_fraud"]))
state.setdefault("decisions", {})  # tx_id -> "fraude" | "legitima"
state.setdefault("selected", None)
state.setdefault("shown", PAGE_SIZE)

# The cost-optimal capacity uses the exact threshold chosen on validation, so the
# numbers match reports/resultados.md; other capacities derive their threshold.
threshold = (meta["threshold"] if state.capacity == default_capacity
             else threshold_for_capacity(all_scores, state.capacity, days))


def select(tx_id: int) -> None:
    state.selected = tx_id


def decide(tx_id: int, decision: str, next_id: int | None) -> None:
    state.decisions[tx_id] = decision
    if next_id is not None:
        state.selected = next_id


def show_more() -> None:
    state.shown += PAGE_SIZE


def set_capacity(value: int) -> None:
    state.capacity = value


# --- Header ---------------------------------------------------------------------------------
st.markdown("## 🔎 Deteção de fraude em transações")
st.markdown(
    "Um modelo dá a cada transação uma **pontuação de risco**. As mais arriscadas viram "
    "**alertas** que um analista revê. Cada alerta vem com as **razões** que o explicam."
)
st.warning("**Dados sintéticos (PaySim). Demonstração técnica.** "
           "Não representa clientes nem transações reais.", icon="⚠️")

tab_review, tab_config, tab_about = st.tabs(
    ["🚨 Rever alertas", "⚙️ Configurar sistema", "ℹ️ Como funciona"])

# === Tab 1: review alerts ===================================================================
with tab_review:
    f1, f2, f3 = st.columns([1.1, 1.6, 2.2], vertical_alignment="bottom")
    day = f1.segmented_control("Dia", list(DAYS), default=14, required=True, key="day",
                               format_func=lambda d: f"Dia {d}")
    level = f2.segmented_control("Nível de risco", ["Todos", "Alto", "Médio", "Baixo"],
                                 default="Todos", required=True, key="level")
    reviewed = state.decisions
    correct = sum(
        (d == "fraude") == bool(queue.loc[queue["tx_id"] == t, "isFraud"].iloc[0])
        for t, d in reviewed.items()
    )
    f3.caption(
        f"Capacidade da equipa: **{fmt_number(state.capacity)} alertas/dia** "
        "(alterar em ⚙️ Configurar sistema)  \n"
        f"Revistos nesta sessão: **{len(reviewed)}** · decisões certas: **{correct}**"
    )

    first, last = DAYS[day]
    day_alerts = queue[(queue["score"] >= threshold) & queue["step"].between(first, last)]
    day_alerts = day_alerts.sort_values("score", ascending=False)
    filtered = day_alerts if level == "Todos" else day_alerts[day_alerts["level"] == level]

    if filtered.empty:
        st.info("Não há alertas com este filtro. Experimenta outro nível de risco "
                "ou aumenta a capacidade em ⚙️ Configurar sistema.")
    else:
        ids = filtered["tx_id"].tolist()
        if state.selected not in ids:
            state.selected = ids[0]

        left, right = st.columns([1, 1.45], gap="large")

        # --- Queue (left) ---
        with left:
            counts = day_alerts["level"].value_counts()
            st.markdown(
                f"**{fmt_number(len(day_alerts))} alertas no dia {day}** · "
                + " · ".join(f"{RISK_DOT[n]} {counts.get(n, 0)} {n.lower()}"
                             for n in ("Alto", "Médio", "Baixo"))
            )
            with st.container(height=600, border=True):
                for row in filtered.head(state.shown).itertuples():
                    mark = {"fraude": "✓ ", "legitima": "✗ "}.get(reviewed.get(row.tx_id), "")
                    st.button(
                        f"{mark}{RISK_DOT[row.level]} **{fmt_percent(row.score, 0)}** · "
                        f"{int(row.hour):02d}h · {row.type} · {fmt_number(row.amount)}",
                        key=f"tx_{row.tx_id}",
                        on_click=select, args=(row.tx_id,),
                        type="primary" if row.tx_id == state.selected else "secondary",
                        width="stretch",
                    )
                if len(filtered) > state.shown:
                    st.button(f"Mostrar mais ({fmt_number(len(filtered) - state.shown)} "
                              "restantes)", on_click=show_more, type="tertiary")

        # --- Selected alert (right) ---
        with right:
            tx = filtered[filtered["tx_id"] == state.selected].iloc[0]
            pos = ids.index(state.selected)
            next_id = ids[pos + 1] if pos + 1 < len(ids) else None
            shap_row = np.array([tx[f"shap_{f}"] for f in features], dtype=float)

            with st.container(border=True):
                h1, h2 = st.columns([3, 1], vertical_alignment="center")
                h1.markdown(f"#### {tx['type']} de {fmt_number(tx['amount'], 2)}")
                h2.badge(f"Risco {tx['level'].lower()}", color=RISK_BADGE[tx["level"]])
                st.markdown(
                    f"{when_label(int(tx['step']))} · origem `{tx['nameOrig']}` → "
                    f"destino `{tx['nameDest']}`  \n"
                    f"Probabilidade estimada de fraude: **{fmt_percent(tx['score'])}**"
                )

                st.markdown("##### Porque foi assinalada")
                for r in top_reasons(features, tx, shap_row, top_k=5):
                    st.markdown(f"{reason_icon(r.feature, tx)} {r.text} "
                                f":gray[· impacto {strength_label(r.shap_value)}]")

                down = [r for r in top_reasons(features, tx, shap_row, top_k=len(features),
                                               only_increasing=False)
                        if not r.increases_risk][:2]
                if down:
                    st.markdown("##### O que baixa o risco")
                    for r in down:
                        st.markdown(f"✅ {r.text} :gray[· impacto {strength_label(r.shap_value)}]")

                st.divider()
                decision = reviewed.get(tx["tx_id"])
                if decision is None:
                    st.markdown("**A tua decisão:**")
                    b1, b2 = st.columns(2)
                    b1.button("🚩 É fraude", key="decide_fraud", width="stretch",
                              on_click=decide, args=(tx["tx_id"], "fraude", next_id))
                    b2.button("👍 É legítima (falso alerta)", key="decide_legit",
                              width="stretch",
                              on_click=decide, args=(tx["tx_id"], "legitima", next_id))
                    st.caption("Ao decidir, a resposta do dataset é revelada e passas ao "
                               "alerta seguinte.")
                else:
                    truth = "fraude" if tx["isFraud"] == 1 else "legitima"
                    said = "fraude" if decision == "fraude" else "legítima"
                    real = "fraude" if truth == "fraude" else "legítima"
                    if decision == truth:
                        st.success(f"Correto: disseste {said} e era {real}.")
                    else:
                        st.error(f"Disseste {said}, mas era {real}.")

            with st.expander("Detalhe técnico: contribuição de cada fator (SHAP)"):
                contrib = pd.DataFrame({
                    "Fator": [FEATURE_LABELS_PT[f] for f in features],
                    "Contribuição": shap_row,
                })
                contrib["Efeito"] = np.where(contrib["Contribuição"] > 0,
                                             "Aumenta o risco", "Baixa o risco")
                st.altair_chart(
                    alt.Chart(contrib).mark_bar(cornerRadiusEnd=3).encode(
                        x=alt.X("Contribuição:Q", title="Contribuição para a pontuação"),
                        y=alt.Y("Fator:N", title=None,
                                sort=alt.EncodingSortField("Contribuição", order="descending"),
                                axis=alt.Axis(labelLimit=260, labelOverlap=False)),
                        color=alt.Color("Efeito:N", legend=alt.Legend(orient="bottom", title=None),
                                        scale=alt.Scale(domain=["Aumenta o risco", "Baixa o risco"],
                                                        range=[COLOR_UP, COLOR_DOWN])),
                        tooltip=["Fator", alt.Tooltip("Contribuição:Q", format="+.2f")],
                    ).properties(height=alt.Step(28)),
                    width="stretch",
                )
                st.caption("Valores SHAP na escala de log-odds: +1 multiplica as chances de "
                           "fraude por ~2,7. \"Forte\" ≥ 1, \"moderado\" ≥ 0,3, "
                           "\"ligeiro\" < 0,3.")

# === Tab 2: configure the system ============================================================
with tab_config:
    st.markdown("### Quantos alertas consegue a equipa rever por dia?")
    st.markdown(
        "O sistema assinala as transações mais arriscadas até esse limite. **Mais alertas** "
        "apanham mais fraudes, mas dão mais trabalho e mais falsos alarmes. "
        "O ★ marca o ponto que **minimiza o custo total**."
    )
    s1, s2 = st.columns([5, 1.3], vertical_alignment="bottom")
    s1.select_slider(
        "Capacidade de revisão (alertas por dia)", options=options, key="capacity",
        format_func=lambda v: f"{fmt_number(v)} ★" if v == default_capacity else fmt_number(v),
    )
    s2.button("★ Usar ponto ótimo", on_click=set_capacity, args=(default_capacity,),
              width="stretch")

    summary = summarize_threshold(all_scores, all_labels, threshold, days,
                                  state.cost_review, state.cost_missed)
    m1, m2, m3 = st.columns(3)
    m1.metric("Fraudes apanhadas", fmt_percent(summary.recall, 0), border=True,
              help=f"{summary.frauds_caught} de {summary.total_frauds} fraudes dos 3 dias.")
    one_in = "—" if not summary.frauds_caught else (
        f"1 em {fmt_number(1 / summary.precision)}")
    m2.metric("Alertas que são mesmo fraude", one_in, border=True,
              help=f"Precisão: {fmt_percent(summary.precision, 1)} dos alertas são fraude.")
    saving = 1 - summary.cost_per_day / summary.cost_no_model_per_day
    m3.metric("Custo estimado por dia", money(summary.cost_per_day), border=True,
              delta=f"-{fmt_percent(saving, 0)} vs. sem sistema", delta_color="inverse",
              help=f"Sem sistema (nenhum alerta): {money(summary.cost_no_model_per_day)} por dia.")

    c = curve(state.cost_review, state.cost_missed)
    c = c[c["alerts_per_day"] >= 1]
    x = alt.X("alerts_per_day:Q", scale=alt.Scale(type="log"), title="Alertas por dia (escala log)")
    here = alt.Chart(pd.DataFrame({"x": [summary.alerts_per_day]})).mark_rule(
        color="#191919", strokeDash=[4, 4]).encode(x="x:Q")
    best = alt.Chart(pd.DataFrame({"x": [optimal_capacity]})).mark_rule(
        color="#8a8a8a", strokeDash=[2, 3]).encode(x="x:Q")
    g1, g2 = st.columns(2)
    g1.altair_chart(
        (alt.Chart(c).mark_line(color=COLOR_UP, strokeWidth=2).encode(
            x=x, y=alt.Y("recall:Q", title=None, axis=alt.Axis(format="%")),
            tooltip=[alt.Tooltip("alerts_per_day:Q", format=",.0f", title="Alertas/dia"),
                     alt.Tooltip("recall:Q", format=".0%", title="Fraudes apanhadas")])
         + best + here).properties(title="% de fraudes apanhadas", height=260),
        width="stretch")
    g2.altair_chart(
        (alt.Chart(c).mark_line(color=COLOR_DOWN, strokeWidth=2).encode(
            x=x, y=alt.Y("cost_per_day:Q", title=None),
            tooltip=[alt.Tooltip("alerts_per_day:Q", format=",.0f", title="Alertas/dia"),
                     alt.Tooltip("cost_per_day:Q", format=",.0f", title="€/dia")])
         + best + here).properties(title="Custo total por dia (€)", height=260),
        width="stretch")
    st.caption("Linha preta: a tua escolha. Linha cinzenta: ponto ótimo (★). "
               f"Detalhe técnico: a tua escolha equivale a alertar quando a probabilidade de "
               f"fraude ≥ {fmt_percent(threshold, 2)}.")

    with st.expander("Pressupostos de custo"):
        st.markdown(
            "O custo total = **custo de rever** cada alerta (verdadeiro ou falso) + "
            "**custo de cada fraude que escapa**. O ★ foi escolhido com os valores por defeito, "
            "num período de dados separado (validação)."
        )
        e1, e2 = st.columns(2)
        e1.number_input("Rever um alerta (€)", 0.0, 1000.0, step=1.0, key="cost_review",
                        help="≈ 10 minutos de um analista a ≈ 30 €/hora.")
        e2.number_input("Uma fraude não detetada (€)", 0.0, 1e6, step=50.0, key="cost_missed")

# === Tab 3: about ===========================================================================
with tab_about:
    st.markdown(f"""
### O que é isto
Uma demonstração de um sistema de deteção de fraude **explicável**: o modelo pontua cada
transação, a equipa revê as mais arriscadas e cada alerta traz as razões em linguagem simples.

### Os dados
[PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1): 30 dias **simulados** de pagamentos
móveis. O dashboard mostra os dias 14 a 16 ({fmt_number(len(scores))} transferências e
levantamentos, {fmt_number(int(all_labels.sum()))} fraudes), que o modelo **nunca viu**
durante o treino.

### Como o modelo decide
Um modelo LightGBM olha para o tipo e o montante da transação, a hora do dia e o
**comportamento da conta de destino** (se é nova, há quanto tempo recebeu dinheiro, se o
montante é invulgar para ela). As razões de cada alerta vêm de valores SHAP, que medem
quanto cada fator empurrou a pontuação para cima ou para baixo.

### Limitações
- Os dados são sintéticos e as fraudes do simulador seguem padrões muito regulares:
  os números **não** representam desempenho real.
- O modelo foi treinado de propósito **sem** o saldo da conta de origem: no PaySim, quase
  todas as fraudes esvaziam a conta, o que tornaria o problema trivial e irrealista.
- Probabilidades muito altas são conservadoras (lê-se "pelo menos X %").

Código, análise e resultados completos: [{REPO_URL}]({REPO_URL})
""")
