"""Smoke test: the Streamlit app runs end to end on the committed app_data/."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"
APP_DATA = APP.parent / "app_data"


@pytest.mark.skipif(not (APP_DATA / "meta.json").exists(), reason="app_data not exported")
def test_app_runs_and_shows_disclaimer_and_reasons() -> None:
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert any("Dados sintéticos (PaySim). Demonstração técnica." in w.value for w in at.warning)
    assert any("Razões principais" in m.value for m in at.markdown)
    assert len(at.metric) >= 4


@pytest.mark.skipif(not (APP_DATA / "meta.json").exists(), reason="app_data not exported")
def test_raising_threshold_reduces_alerts() -> None:
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    low = at.metric[0].value
    at.select_slider[0].set_value(0.9).run()  # highest option offered
    assert not at.exception
    high = at.metric[0].value
    as_int = lambda s: int(s.replace(" ", ""))  # noqa: E731
    assert as_int(high) < as_int(low)
