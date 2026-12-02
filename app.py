"""Streamlit dashboard for fraud analysts (entry point).

Pages (in views/):
- home.py: what the project is, how it works and how to use the app.
- queue.py: the analyst's alert queue with plain-language explanations.
- config.py: review capacity -> frauds caught, false alarms and cost.

Reads only the small precomputed files in app_data/ (see
src/fraud_detection/export_app_data.py): no model, no shap at runtime.

Run locally:  uv run streamlit run app.py
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from views.common import init_state, inject_css  # noqa: E402

st.set_page_config(page_title="Deteção de fraude explicável", page_icon=":material/shield:",
                   layout="wide", initial_sidebar_state="collapsed")
inject_css()
init_state()

navigation = st.navigation(
    [
        st.Page("views/home.py", title="Início", icon=":material/home:", default=True),
        st.Page("views/queue.py", title="Fila de alertas", icon=":material/notifications:"),
        st.Page("views/config.py", title="Configuração", icon=":material/tune:"),
    ],
    position="top",
)
navigation.run()
