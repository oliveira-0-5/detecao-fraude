"""Alert queue: the analyst's daily list and the explanation of the selected alert."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from fraud_detection.dashboard import strength_label, when_label
from fraud_detection.reasons import FEATURE_LABELS_PT, fmt_number, fmt_percent, top_reasons
from views.common import (
    COLOR_DOWN,
    COLOR_UP,
    DAYS,
    RISK_CLASS,
    RISK_COLOR,
    current_threshold,
    decisions_summary,
    esc,
    load_data,
    page_header,
)

PAGE_SIZE = 30
state = st.session_state
scores, queue, meta = load_data()
features: list[str] = meta["features"]
threshold = current_threshold()


def select(tx_id: int) -> None:
    state.selected = tx_id


def decide(tx_id: int, decision: str) -> None:
    # Stay on the same alert so the analyst sees whether the decision was right.
    state.decisions[tx_id] = decision


def show_more() -> None:
    state.shown += PAGE_SIZE


page_header(
    "Fila de alertas",
    "As transações que o sistema assinalou, ordenadas do maior para o menor risco. "
    "Seleciona um alerta para ver porque foi assinalado e regista a tua decisão.",
)
st.write("")

# --- Filters --------------------------------------------------------------------------------
f1, f2, f3 = st.columns([1.1, 1.6, 2.3], vertical_alignment="bottom")
day = f1.segmented_control("Dia", list(DAYS), default=14, required=True, key="_day",
                           format_func=lambda d: f"Dia {d}")
level = f2.segmented_control("Nível de risco", ["Todos", "Alto", "Médio", "Baixo"],
                             default="Todos", required=True, key="_level")
n_reviewed, n_correct = decisions_summary(queue)
f3.markdown(
    f'<div class="queue-sub" style="margin:0">Capacidade da equipa: '
    f'<b>{fmt_number(state.capacity)} alertas por dia</b> (ajustável em Configuração).<br>'
    f'Decisões nesta sessão: <b>{n_reviewed}</b>, das quais <b>{n_correct}</b> certas.</div>',
    unsafe_allow_html=True,
)

first, last = DAYS[day]
day_alerts = queue[(queue["score"] >= threshold) & queue["step"].between(first, last)]
day_alerts = day_alerts.sort_values("score", ascending=False)
filtered = day_alerts if level == "Todos" else day_alerts[day_alerts["level"] == level]

if filtered.empty:
    st.info("Não há alertas com este filtro. Escolhe outro nível de risco ou aumenta a "
            "capacidade na página Configuração.")
    st.stop()

ids = filtered["tx_id"].tolist()
if state.selected not in ids:
    state.selected = ids[0]

left, right = st.columns([1, 1.45], gap="large")

# --- Queue (left) -----------------------------------------------------------------------------
with left:
    counts = day_alerts["level"].value_counts()
    st.markdown(
        f'<div class="queue-head">{fmt_number(len(day_alerts))} alertas no dia {day}</div>'
        f'<div class="queue-sub">{counts.get("Alto", 0)} de risco alto · '
        f'{counts.get("Médio", 0)} médio · {counts.get("Baixo", 0)} baixo</div>',
        unsafe_allow_html=True,
    )
    visible = filtered.head(state.shown)
    # Reviewed alerts: green tint if the decision was right, red if wrong
    # (the selected alert keeps its blue highlight).
    tints = []
    for row in visible.itertuples():
        done = state.decisions.get(row.tx_id)
        if done and row.tx_id != state.selected:
            is_correct = (done == "fraude") == (row.isFraud == 1)
            css = ("background:#ecfdf3!important;border-color:#86d5a6!important" if is_correct
                   else "background:#fef3f2!important;border-color:#f4a8a1!important")
            tints.append(f".st-key-tx_{row.tx_id} button {{{css}}}")
    if tints:
        st.html(f"<style>{''.join(tints)}</style>")

    with st.container(height=640, border=False, key="queue"):
        for row in visible.itertuples():
            done = state.decisions.get(row.tx_id)
            status = ""
            if done:
                is_correct = (done == "fraude") == (row.isFraud == 1)
                status = ("  :green[:material/check_circle:]" if is_correct
                          else "  :red[:material/cancel:]")
            st.button(
                f":{RISK_COLOR[row.level]}[●] **{fmt_percent(row.score, 0)}** · "
                f"{int(row.hour):02d}h · {row.type} · {fmt_number(row.amount)}{status}",
                key=f"tx_{row.tx_id}",
                on_click=select, args=(row.tx_id,),
                type="primary" if row.tx_id == state.selected else "secondary",
                width="stretch",
            )
        if len(filtered) > state.shown:
            st.button(f"Mostrar mais ({fmt_number(len(filtered) - state.shown)} restantes)",
                      on_click=show_more, type="tertiary", icon=":material/expand_more:")

# --- Selected alert (right) -------------------------------------------------------------------
with right:
    tx = filtered[filtered["tx_id"] == state.selected].iloc[0]
    pos = ids.index(state.selected)
    next_id = ids[pos + 1] if pos + 1 < len(ids) else None
    shap_row = np.array([tx[f"shap_{f}"] for f in features], dtype=float)

    with st.container(border=True):
        st.markdown(
            f'<span class="risk {RISK_CLASS[tx["level"]]}">Risco {esc(tx["level"]).lower()}'
            f'</span>'
            f'<div class="tx-amount" style="margin-top:.6rem">{esc(tx["type"])} de '
            f'{fmt_number(tx["amount"], 2)}</div>'
            f'<div class="tx-meta">{when_label(int(tx["step"]))} · origem '
            f'<code>{esc(tx["nameOrig"])}</code> → destino <code>{esc(tx["nameDest"])}</code>'
            f'</div>'
            f'<div class="tx-prob">Probabilidade estimada de fraude: '
            f'<b>{fmt_percent(tx["score"])}</b></div>',
            unsafe_allow_html=True,
        )

        up = top_reasons(features, tx, shap_row, top_k=5)
        html_up = "".join(
            f'<div class="reason up"><span class="strength">{strength_label(r.shap_value)}'
            f'</span><span>{esc(r.text)}</span></div>' for r in up
        ) or '<div class="note">Nenhum fator relevante aumentou o risco.</div>'
        st.markdown(f'<div class="block-label">Porque foi assinalada</div>{html_up}',
                    unsafe_allow_html=True)

        down = [r for r in top_reasons(features, tx, shap_row, top_k=len(features),
                                       only_increasing=False) if not r.increases_risk][:2]
        if down:
            html_down = "".join(
                f'<div class="reason down"><span class="strength">'
                f'{strength_label(r.shap_value)}</span><span>{esc(r.text)}</span></div>'
                for r in down
            )
            st.markdown(f'<div class="block-label">O que baixa o risco</div>{html_down}',
                        unsafe_allow_html=True)

        st.markdown('<div class="block-label">A tua decisão</div>', unsafe_allow_html=True)
        decision = state.decisions.get(tx["tx_id"])
        if decision is None:
            b1, b2 = st.columns(2)
            b1.button("Confirmar fraude", key="decide_fraud", width="stretch",
                      icon=":material/flag:", type="primary",
                      on_click=decide, args=(tx["tx_id"], "fraude"))
            b2.button("Falso alerta", key="decide_legit", width="stretch",
                      icon=":material/check_circle:",
                      on_click=decide, args=(tx["tx_id"], "legitima"))
            st.caption("Depois de decidires, a resposta do dataset é revelada aqui.")
        else:
            truth = "fraude" if tx["isFraud"] == 1 else "legitima"
            said = "fraude" if decision == "fraude" else "legítima"
            real = "fraude" if truth == "fraude" else "legítima"
            if decision == truth:
                st.success(f"**Decisão correta.** Marcaste como {said} e era {real}.",
                           icon=":material/task_alt:")
            else:
                st.error(f"**Decisão errada.** Marcaste como {said}, mas era {real}.",
                         icon=":material/cancel:")
            if next_id is not None:
                st.button("Alerta seguinte", key="next_alert", icon=":material/arrow_forward:",
                          type="primary", on_click=select, args=(next_id,))

    with st.expander("Detalhe técnico: contribuição de cada fator (SHAP)"):
        contrib = pd.DataFrame({"Fator": [FEATURE_LABELS_PT[f] for f in features],
                                "Contribuição": shap_row})
        contrib["Efeito"] = np.where(contrib["Contribuição"] > 0, "Aumenta o risco",
                                     "Baixa o risco")
        st.altair_chart(
            alt.Chart(contrib).mark_bar(cornerRadiusEnd=3).encode(
                x=alt.X("Contribuição:Q", title="Contribuição para o risco"),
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
        st.caption("Valores SHAP em log-odds: +1 multiplica as chances de fraude por cerca de "
                   "2,7. Forte ≥ 1; moderado ≥ 0,3; ligeiro < 0,3.")
