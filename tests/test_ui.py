"""Offline test of the Streamlit interface (ui/app.py): the LLM is replaced by scripted replies, and Streamlit's
AppTest clicks through describe -> clarify -> approve -> model change -> full simulation.

Run from the repository root:  python -m pytest -q tests/test_ui.py
"""
import json
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

st_testing = pytest.importorskip("streamlit.testing.v1")

import agents.modeler as modeler_mod  # noqa: E402
import agents.skeptic as skeptic_mod  # noqa: E402
from agents.llm import FakeLLM  # noqa: E402
from test_modeler import cap_edit, parse_reply, reply  # noqa: E402

APP = str(ROOT / "ui" / "app.py")


def wait_for_job(at, timeout=300):
    """Agent calls run in the background; rerun the page (as the timer does every second) until the job is done."""
    t0 = time.time()
    while at.session_state.job is not None:
        assert time.time() - t0 < timeout, "background job did not finish"
        time.sleep(0.2)
        at.run(timeout=timeout)
    return at


APPROVE = json.dumps({"verdict": "approve", "summary": "The change matches the confirmed disruption.",
                      "objections": [], "warning_judgments": [], "changed_items_reviewed": [],
                      "residual_risks": []})


@pytest.fixture
def fake_llm(monkeypatch, tmp_path):
    """One scripted conversation: a question, a clear reading, a correct draft, and a skeptic approval."""
    question = parse_reply(fields={"start_period": None, "end_period": None}, quotes={"start_period": "", "end_period": ""},
                           missing=["start_period", "end_period"], questions=["Which periods are affected?"])
    fake = HeldLLM([question, parse_reply(), reply(cap_edit("optimization_engine.py"), cap_edit("world.py")),
                    APPROVE])
    monkeypatch.setattr(modeler_mod, "LLMClient", lambda role="modeler", *a, **k: fake)
    monkeypatch.setattr(skeptic_mod, "LLMClient", lambda role="skeptic", *a, **k: fake)
    monkeypatch.setenv("TWIN_WORK", str(tmp_path / "work"))
    monkeypatch.setenv("VT_ARC_API_KEY", "test-key")
    yield fake
    fake.release.set()          # never leave a background job waiting after the test


class HeldLLM(FakeLLM):
    """Scripted replies; the draft call (the third) waits until released, so the test can look at the page while
    the modeler is still working."""

    def __init__(self, replies):
        super().__init__(replies)
        self.release = threading.Event()

    def chat(self, messages, **kw):
        if len(self.calls) == 2:
            self.release.wait(30)
        return super().chat(messages, **kw)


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
    at.button[0].click().run()                                   # "Send to the modeler" -> parse job starts
    assert at.session_state.stage == "parsing"
    assert any("elapsed" in i.value for i in at.info)            # the live timer is on the page
    wait_for_job(at)                                             # -> question
    assert not at.exception, at.exception
    assert at.session_state.stage == "clarify"
    assert any("Which periods" in m.markdown[0].value for m in at.chat_message)

    at.text_area[0].input("periods 3 to 8")                      # fill the form without leaving it
    at.button(key="FormSubmitter:answer-Send answer").click().run()   # answer -> parse -> ready
    wait_for_job(at)
    assert at.session_state.stage == "confirm"
    assert "S2" in at.session_state.parse.confirmation_text

    approve = next(b for b in at.button if b.label == "Approve")
    approve.click().run()                                        # approve -> draft starts in the background
    assert at.session_state.stage == "reviewing"
    at.run()                                                     # the next refresh, while the modeler still works
    assert at.session_state.job is not None
    assert not any(b.label == "Approve" for b in at.button)      # the pop-up is closed: the main page is shown
    assert any("Approved disruption" in m.value for m in at.success)
    assert any("elapsed" in i.value and "since approval" in i.value for i in at.info)   # the live timer
    fake_llm.release.set()
    wait_for_job(at)                                             # -> checks and skeptic done
    assert not at.exception, at.exception
    assert at.session_state.stage == "reviewed"
    assert at.session_state.review.status == "approved"
    res = at.session_state.result
    assert res.status == "ready_for_review"
    assert (tmp_path / "work" / "templates" / "taiwan_capacity_loss.json").exists()
    assert any("80" in str(df.value.to_dict()) for df in at.dataframe)       # the change table shows 80 -> 40

    run = next(b for b in at.button if b.label == "Run full simulation")
    run.click().run(timeout=300)
    wait_for_job(at)
    assert not at.exception, at.exception
    assert any("Time taken since approval" in c.value for c in at.caption)
    r = at.session_state.run["results"]
    assert r["scenarios"]["recovery"]["fill_rate_mean"] > r["scenarios"]["do_nothing"]["fill_rate_mean"]
    assert len(fake_llm.calls) == 4                              # parse x2, draft, skeptic; reruns repeated none


# ---- data and network tabs
@pytest.mark.parametrize("ds", ["small", "medium-brunel", "medium-supplygraph"])
def test_network_frames_and_tables(ds):
    from twin.schema import load_dataset
    from ui.data_views import data_tables, network_chart, network_frames
    net = load_dataset(ROOT / "datasets" / ds)
    tables = data_tables(net)
    assert len(tables["Suppliers"]) == len(net.suppliers) and len(tables["Lanes"]) == len(net.lanes)
    nodes, edges = network_frames(net)
    assert len(edges) == len({(s, w) for s, _, w in net.routes()})           # one line per lane in use
    assert set(edges["supplier"]) <= set(nodes["id"]) and set(edges["customer"]) <= set(nodes["id"])
    assert nodes["y"].between(0, 1).all()
    network_chart(nodes, edges).to_dict()                                      # the chart spec builds


def test_network_marks_suppliers_changed_by_the_draft():
    from twin.schema import load_dataset
    from ui.data_views import changed_suppliers, network_frames
    net = load_dataset(ROOT / "datasets/medium-brunel")
    hi = changed_suppliers({"world_parameters": ["offer_capacity[PLANT03,F01] periods 14-27: None -> 0",
                                                 "supplier_capacity[PLANT03] periods 14-27: 1013 -> 0"]}, net)
    assert hi == {"PLANT03"}
    nodes, edges = network_frames(net, "F02", hi)                              # F02: PLANT02 or PLANT03
    assert set(nodes[nodes.kind == "Supplier"].id) == {"PLANT02", "PLANT03"}
    assert nodes.set_index("id").loc["PLANT03", "changed"] and edges[edges.supplier == "PLANT03"].changed.all()


def test_data_and_network_tabs_render():
    at = st_testing.AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    labels = [t.label for t in at.tabs]
    assert {"Planner", "Supply chain data", "Network", "Suppliers", "Lanes", "Settings"} <= set(labels)
    at.selectbox(key="dataset_label").set_value("Small example").run()
    at.multiselect(key="net_prod").set_value(["P2"]).run()
    assert not at.exception
    assert any("Who can supply P2" in m.value for m in at.markdown)
    at.multiselect(key="data_sup").set_value(["S1"]).run()                  # data filters
    at.text_input(key="data_search").input("W2").run()
    assert not at.exception
    assert any(" rows · " in c.value for c in at.caption)
    at.multiselect(key="show_Lanes").set_value(["From supplier", "To"]).run()   # column controls
    lead = next(o for o in at.multiselect(key="by_Lanes").options if o.startswith("Lead time"))
    at.multiselect(key="by_Lanes").set_value([lead]).run()
    assert not at.exception
    assert any(s.key == f"f_Lanes_{lead}" for s in at.slider)
    assert any("of 4 columns" in c.value for c in at.caption)


def test_filter_table():
    from twin.schema import load_dataset
    from ui.data_views import data_tables, filter_table
    net = load_dataset(ROOT / "datasets/medium-brunel")
    t = data_tables(net)
    lanes = filter_table(t["Lanes"], suppliers=["PLANT03"], customers=["C01", "C02"])
    assert set(lanes["From supplier"]) == {"PLANT03"} and set(lanes["To"]) == {"C01", "C02"}
    assert len(filter_table(t["Products"], suppliers=["PLANT03"])) == len(t["Products"])   # no supplier column
    port04 = filter_table(t["Suppliers"], search="port04")                                  # case-insensitive
    assert set(port04["Supplier"]) == {"PLANT03", "PLANT08", "PLANT09", "PLANT11", "PLANT12", "PLANT13", "PLANT19"}


def test_network_filters():
    from twin.schema import load_dataset
    from ui.data_views import network_frames
    net = load_dataset(ROOT / "datasets/medium-brunel")
    _, e = network_frames(net, {"F02", "F05"}, customers={"C01"})
    assert set(e.customer) == {"C01"} and set(e.supplier) == {"PLANT02", "PLANT03"}   # F05 is only needed at C09
    _, e = network_frames(net, lead_range=(10, 20))
    assert set(e.supplier) == {"PLANT02"}                                     # the only 14-day lanes
    n, e = network_frames(net, highlight={"PLANT03"}, changed_only=True)
    assert set(e.supplier) == {"PLANT03"}
    n, e = network_frames(net, suppliers={"PLANT01"}, products={"F04"})       # PLANT01 does not make F04
    assert e.empty and n.empty


def test_apply_column_filters():
    from twin.schema import load_dataset
    from ui.data_views import apply_column_filters, data_tables, is_number_column
    net = load_dataset(ROOT / "datasets/medium-brunel")
    t = data_tables(net)
    lanes = t["Lanes"]
    lead = next(c for c in lanes.columns if c.startswith("Lead time"))
    assert is_number_column(lanes[lead]) and not is_number_column(lanes["To"])
    long = apply_column_filters(lanes, {lead: (10, 20, False)})
    assert set(long["From supplier"]) == {"PLANT02"}                        # the only 14-day lanes
    two = apply_column_filters(lanes, {"To": ["C01", "C02"], "From supplier": "plant03"})
    assert set(two["To"]) == {"C01", "C02"} and set(two["From supplier"]) == {"PLANT03"}
    assert len(apply_column_filters(lanes, {"To": [], "missing column": ["x"]})) == len(lanes)
    offers = t["Supplier offers"]
    cap = next(c for c in offers.columns if c.startswith("Capacity"))
    if offers[cap].isna().any():                                           # no-limit offers kept only on request
        lo, hi = offers[cap].min(), offers[cap].max()
        assert len(apply_column_filters(offers, {cap: (lo, hi, True)})) == len(offers)
        assert len(apply_column_filters(offers, {cap: (lo, hi, False)})) == offers[cap].notna().sum()
