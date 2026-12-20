"""Smoke test: the app runs on the committed outputs alone. Run src/final.py first."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "streamlit_app.py"
needs_run = pytest.mark.skipif(not (ROOT / "data" / "processed" / "holdout_2026.csv").exists(),
                               reason="run src/final.py first")


@needs_run
def test_app_runs_without_errors():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert len(at.tabs) == 4
    assert at.metric[0].value.startswith("$1.155B")


def test_app_reads_only_committed_outputs():
    text = APP.read_text()
    assert "interim" not in text and "raw" not in text.replace("draw", "")
