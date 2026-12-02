"""Shared data, state and styling for the dashboard pages.

State that must survive page changes (capacity, costs, decisions) lives in
plain session_state keys. Widgets use their own "_"-prefixed keys and copy their
value over on change, because Streamlit discards a widget's state when the
widget is not rendered (i.e. when the user is on another page).
"""

import html
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # package importable without pip install

from fraud_detection.dashboard import (  # noqa: E402
    capacity_for_threshold,
    capacity_options,
    risk_level,
    threshold_for_capacity,
)

APP_DATA = ROOT / "app_data"
DISCLAIMER = "Dados sintéticos (PaySim). Demonstração técnica."
TOTAL_PAYSIM_TRANSACTIONS = 6_362_620  # whole dataset, all types (EDA)
DAYS = {14: (337, 360), 15: (361, 384), 16: (385, 408)}  # test period, inclusive steps
RISK_CLASS = {"Alto": "alto", "Médio": "medio", "Baixo": "baixo"}
RISK_COLOR = {"Alto": "red", "Médio": "orange", "Baixo": "gray"}
COLOR_UP = "#c92a2a"
COLOR_DOWN = "#2b8a3e"
COLOR_LINE = "#1d4ed8"


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    scores = pd.read_parquet(APP_DATA / "scores.parquet")
    queue = pd.read_parquet(APP_DATA / "queue.parquet")
    queue["level"] = queue["score"].map(risk_level)
    meta = json.loads((APP_DATA / "meta.json").read_text(encoding="utf-8"))
    return scores, queue, meta


def capacity_setup() -> tuple[float, int, list[int]]:
    """(cost-optimal capacity, its rounded value used as default, slider options)."""
    scores, queue, meta = load_data()
    optimal = capacity_for_threshold(scores["score"].to_numpy(), meta["threshold"],
                                     meta["test_days"])
    max_capacity = len(queue) / meta["test_days"]
    return optimal, int(round(optimal, -1)), capacity_options(optimal, max_capacity)


def init_state() -> None:
    _, _, meta = load_data()
    _, default_capacity, _ = capacity_setup()
    state = st.session_state
    state.setdefault("capacity", default_capacity)
    state.setdefault("cost_review", float(meta["cost_review"]))
    state.setdefault("cost_missed", float(meta["cost_missed_fraud"]))
    state.setdefault("decisions", {})  # tx_id -> "fraude" | "legitima"
    state.setdefault("selected", None)
    state.setdefault("shown", 30)


def current_threshold() -> float:
    """Probability threshold implied by the chosen capacity.

    At the cost-optimal capacity the exact threshold chosen on validation is
    used, so the numbers match reports/resultados.md.
    """
    scores, _, meta = load_data()
    _, default_capacity, _ = capacity_setup()
    if st.session_state.capacity == default_capacity:
        return meta["threshold"]
    return threshold_for_capacity(scores["score"].to_numpy(), st.session_state.capacity,
                                  meta["test_days"])


def esc(text: object) -> str:
    return html.escape(str(text))


def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="page-title">{esc(title)}</div>'
        f'<div class="page-sub">{esc(subtitle)}</div>'
        f'<span class="pill">{DISCLAIMER} Não representa clientes reais.</span>',
        unsafe_allow_html=True,
    )


def decisions_summary(queue: pd.DataFrame) -> tuple[int, int]:
    decisions = st.session_state.decisions
    if not decisions:
        return 0, 0
    truth = queue.set_index("tx_id").loc[list(decisions), "isFraud"]
    correct = sum((d == "fraude") == bool(truth[t]) for t, d in decisions.items())
    return len(decisions), int(correct)


CSS = """
<style>
.block-container {padding-top: 3.2rem; max-width: 1180px;}
h1, h2, h3, h4 {letter-spacing: -0.01em;}

/* --- landing --- */
.hero {padding: 2.6rem 2.6rem 2.2rem; border-radius: 16px; border: 1px solid #e2e8f5;
       background: linear-gradient(135deg, #eef3ff 0%, #f8faff 45%, #ffffff 100%);}
.eyebrow {font-size: .78rem; letter-spacing: .09em; font-weight: 700; color: #1d4ed8;
          text-transform: uppercase;}
.hero-title {font-size: 2.7rem; line-height: 1.12; font-weight: 750; color: #0f172a;
             margin: .5rem 0 .9rem;}
.lead {font-size: 1.13rem; line-height: 1.6; color: #475569; max-width: 780px;
       margin-bottom: 1.1rem;}
.pill {display: inline-block; padding: .28rem .75rem; border-radius: 999px; font-size: .84rem;
       background: #fff8eb; color: #8a5300; border: 1px solid #f3d9a6; font-weight: 500;}
.stat {border: 1px solid #e5e7eb; border-radius: 12px; padding: 1.15rem 1.25rem;
       background: #fff; height: 100%;}
.stat .num {font-size: 2.05rem; font-weight: 750; color: #0f172a; line-height: 1.1;}
.stat .lbl {color: #475569; font-size: .92rem; margin-top: .35rem; line-height: 1.45;}
.section-title {font-size: 1.4rem; font-weight: 750; color: #0f172a; margin: 2.4rem 0 .25rem;}
.section-sub {color: #64748b; margin-bottom: 1.1rem; font-size: 1rem;}
.step {border: 1px solid #e5e7eb; border-radius: 12px; padding: 1.25rem; background: #fff;
       height: 100%;}
.step .n {width: 30px; height: 30px; border-radius: 50%; background: #1d4ed8; color: #fff;
          display: flex; align-items: center; justify-content: center; font-weight: 700;
          font-size: .9rem; margin-bottom: .8rem;}
.step .t {font-size: 1.05rem; font-weight: 700; color: #0f172a; margin-bottom: .4rem;}
.step .d {color: #475569; font-size: .93rem; line-height: 1.55;}
.card-t {font-size: 1.15rem; font-weight: 700; color: #0f172a; margin-bottom: .35rem;}
.card-d {color: #475569; font-size: .95rem; line-height: 1.55; margin-bottom: .6rem;}
.note {color: #475569; font-size: .95rem; line-height: 1.6;}
.note b {color: #0f172a;}

/* --- page headers --- */
.page-title {font-size: 1.9rem; font-weight: 750; color: #0f172a; margin-bottom: .2rem;}
.page-sub {color: #64748b; font-size: 1.02rem; margin-bottom: .7rem; max-width: 820px;}

/* --- call-to-action links styled as buttons --- */
.st-key-cta a, .st-key-cta2 a {border-radius: 8px; padding: .55rem 1rem;
    border: 1px solid #1d4ed8; justify-content: center;}
.st-key-cta a {background: #1d4ed8 !important;}
.st-key-cta a:hover, .st-key-cta a:focus {background: #1e3a8a !important;
    border-color: #1e3a8a;}
.st-key-cta a p, .st-key-cta a span {color: #ffffff !important; font-weight: 600;}
.st-key-cta2 a {background: #ffffff !important;}
.st-key-cta2 a:hover, .st-key-cta2 a:focus {background: #eef3ff !important;}
.st-key-cta2 a p, .st-key-cta2 a span {color: #1d4ed8 !important; font-weight: 600;}

/* --- alert queue --- */
.st-key-queue button {justify-content: flex-start; padding-left: .9rem;}
.st-key-queue button > div {justify-content: flex-start; width: 100%;}
.st-key-queue [data-testid="stMarkdownContainer"] p {text-align: left;}
.queue-head {font-weight: 600; color: #0f172a; margin-bottom: .2rem;}
.queue-sub {color: #64748b; font-size: .88rem; margin-bottom: .6rem;}
.tx-amount {font-size: 1.75rem; font-weight: 750; color: #0f172a; line-height: 1.2;}
.tx-meta {color: #64748b; font-size: .92rem; margin: .25rem 0 .2rem;}
.tx-prob {color: #0f172a; font-size: 1rem; margin-bottom: .4rem;}
.risk {display: inline-block; font-size: .74rem; font-weight: 700; letter-spacing: .06em;
       text-transform: uppercase; padding: .22rem .6rem; border-radius: 6px;}
.risk.alto {background: #ffe3e3; color: #b42318;}
.risk.medio {background: #fff1db; color: #b54708;}
.risk.baixo {background: #eef0f3; color: #475467;}
.block-label {font-size: .78rem; font-weight: 700; letter-spacing: .07em; color: #64748b;
              text-transform: uppercase; margin: 1.1rem 0 .5rem;}
.reason {display: flex; gap: .75rem; align-items: flex-start; padding: .62rem .85rem;
         border-radius: 8px; margin-bottom: .45rem; font-size: .97rem; color: #1f2937;
         line-height: 1.45;}
.reason.up {background: #fff6f6; border-left: 3px solid #c92a2a;}
.reason.down {background: #f3faf5; border-left: 3px solid #2b8a3e;}
.strength {flex: 0 0 auto; min-width: 74px; text-align: center; font-size: .7rem;
           font-weight: 700; text-transform: uppercase; letter-spacing: .05em;
           padding: .14rem .45rem; border-radius: 999px; background: #fff;
           border: 1px solid #e5e7eb; color: #475569; margin-top: .12rem;}
</style>
"""


def inject_css() -> None:
    st.html(CSS)
