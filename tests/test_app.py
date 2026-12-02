"""Smoke tests: every dashboard page runs end to end on the committed app_data/."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app.py"

pytestmark = pytest.mark.skipif(not (ROOT / "app_data" / "meta.json").exists(),
                                reason="app_data not exported")
DISCLAIMER = "Dados sintéticos (PaySim). Demonstração técnica."


def run(page: str | None = None) -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    if page:
        at.switch_page(page).run()
    assert not at.exception, at.exception
    return at


def all_markdown(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def test_home_explains_project_and_shows_disclaimer() -> None:
    text = all_markdown(run())
    assert DISCLAIMER in text
    assert "Como funciona" in text
    assert "Como usar a aplicação" in text


def test_queue_shows_reasons_and_decision_reveals_answer() -> None:
    at = run("views/queue.py")
    assert "Porque foi assinalada" in all_markdown(at)
    at.button(key="decide_fraud").click().run()
    assert not at.exception
    assert "Decisões nesta sessão: <b>1</b>" in all_markdown(at)
    # Feedback is shown on the same alert (no auto-advance)...
    feedback = [s.value for s in at.success] + [e.value for e in at.error]
    assert len(feedback) == 1 and "Decisão" in feedback[0]
    # ...and the analyst moves on explicitly.
    at.button(key="next_alert").click().run()
    assert not at.exception
    assert not at.success and not at.error
    assert at.button(key="decide_fraud")  # next alert is still undecided
    # The reviewed alert in the queue shows a tick (right) or a cross (wrong).
    reviewed = [b for b in at.button if b.key and b.key.startswith("tx_")
                and (":material/check_circle:" in b.label or ":material/cancel:" in b.label)]
    assert len(reviewed) == 1


def test_config_default_matches_report_and_capacity_changes_it() -> None:
    at = run("views/config.py")
    recall = next(m for m in at.metric if m.label == "Fraudes apanhadas")
    cost = next(m for m in at.metric if m.label == "Custo estimado por dia")
    assert recall.value == "80 %"
    assert cost.value == "50 262 €"  # reports/resultados.md

    at.select_slider(key="_capacity").set_value(100).run()
    assert not at.exception
    recall = next(m for m in at.metric if m.label == "Fraudes apanhadas")
    assert int(recall.value.split()[0]) < 80

    next(b for b in at.button if b.label == "Usar o ponto ótimo").click().run()
    recall = next(m for m in at.metric if m.label == "Fraudes apanhadas")
    assert recall.value == "80 %"
    assert not at.warning  # no "value set via Session State API" warning
