"""Offline test of the Streamlit interface (ui/app.py): the LLM is replaced by scripted replies, and Streamlit's
AppTest clicks through describe -> clarify -> approve -> model change -> full simulation.

Run from the repository root:  python -m pytest -q tests/test_ui.py
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

st_testing = pytest.importorskip("streamlit.testing.v1")

import agents.modeler as modeler_mod  # noqa: E402
from agents.llm import FakeLLM  # noqa: E402
from test_modeler import cap_edit, parse_reply, reply  # noqa: E402

APP = str(ROOT / "ui" / "app.py")


@pytest.fixture
def fake_llm(monkeypatch, tmp_path):
    """One scripted conversation: a question, then a clear reading, then a correct draft."""
    question = parse_reply(fields={"start_period": None, "end_period": None}, quotes={"start_period": "", "end_period": ""},
                           missing=["start_period", "end_period"], questions=["Which periods are affected?"])
    fake = FakeLLM([question, parse_reply(), reply(cap_edit("optimization_engine.py"), cap_edit("world.py"))])
    monkeypatch.setattr(modeler_mod, "LLMClient", lambda role="modeler", *a, **k: fake)
    monkeypatch.setenv("TWIN_WORK", str(tmp_path / "work"))
    monkeypatch.setenv("VT_ARC_API_KEY", "test-key")
    return fake


def test_first_page_renders():
    at = st_testing.AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value == "Disruption Recovery Planner"
    assert at.text_area[0].label.startswith("Describe the disruption")


def test_full_flow_with_scripted_llm(fake_llm, tmp_path):
    at = st_testing.AppTest.from_file(APP, default_timeout=180)
    at.run()
    at.selectbox(key="dataset_label").set_value("Small example").run()
    at.text_area[0].input("Our supplier in Taiwan lost half its capacity.").run()
    at.button[0].click().run()                                   # "Send to the modeler" -> parse -> question
    assert not at.exception, at.exception
    assert at.session_state.stage == "clarify"
    assert any("Which periods" in m.markdown[0].value for m in at.chat_message)

    at.text_area[0].input("periods 3 to 8").run()
    at.button(key="FormSubmitter:answer-Send answer").click().run()   # answer -> parse -> ready
    assert at.session_state.stage == "confirm"
    assert "S2" in at.session_state.parse.confirmation_text

    approve = next(b for b in at.button if b.label == "Approve")
    approve.click().run()                                        # approve -> draft -> checks
    assert not at.exception, at.exception
    assert at.session_state.stage == "drafted"
    res = at.session_state.result
    assert res.status == "ready_for_review"
    assert (tmp_path / "work" / "templates" / "taiwan_capacity_loss.json").exists()
    assert any("80" in str(df.value.to_dict()) for df in at.dataframe)       # the change table shows 80 -> 40

    run = next(b for b in at.button if b.label == "Run full simulation")
    run.click().run(timeout=300)
    assert not at.exception, at.exception
    r = at.session_state.run["results"]
    assert r["scenarios"]["recovery"]["fill_rate_mean"] > r["scenarios"]["do_nothing"]["fill_rate_mean"]
    assert len(fake_llm.calls) == 3                              # reruns never repeated an LLM call
