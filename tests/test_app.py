"""Smoke tests: the Streamlit app runs end to end on the committed app_data/."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"
APP_DATA = APP.parent / "app_data"

pytestmark = pytest.mark.skipif(not (APP_DATA / "meta.json").exists(),
                                reason="app_data not exported")


def run_app() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    return at


def test_app_runs_with_disclaimer_tabs_and_reasons() -> None:
    at = run_app()
    assert any("Dados sintéticos (PaySim). Demonstração técnica." in w.value for w in at.warning)
    assert len(at.tabs) == 3
    assert any("Porque foi assinalada" in m.value for m in at.markdown)


def test_default_capacity_matches_report() -> None:
    at = run_app()
    recall = next(m for m in at.metric if m.label == "Fraudes apanhadas")
    cost = next(m for m in at.metric if m.label == "Custo estimado por dia")
    assert recall.value == "80 %"
    assert cost.value == "50 262 €"  # reports/resultados.md


def test_lower_capacity_catches_fewer_frauds() -> None:
    at = run_app()
    at.select_slider(key="capacity").set_value(100).run()
    assert not at.exception
    recall = next(m for m in at.metric if m.label == "Fraudes apanhadas")
    assert int(recall.value.split()[0]) < 80


def test_deciding_reveals_the_answer() -> None:
    at = run_app()
    at.button(key="decide_fraud").click().run()
    assert not at.exception
    # The first alert of day 14 is now reviewed; the next one is selected and the
    # session counter shows one review.
    assert any("Revistos nesta sessão: **1**" in c.value for c in at.caption)
