"""Streamlit interface: describe a disruption in plain language, approve how it was understood, see the model change.

Run from the repository root:   streamlit run ui/app.py

HOW TO READ THIS FILE
  The page is a small state machine kept in st.session_state["stage"]:
    "describe"  text box for the disruption report (requirement 2)
    "clarify"   the modeler asked questions (it never assumes missing values, requirement 6); the user answers
    "confirm"   a pop-up shows the confirmation text written by code and the template; approve or correct
                (requirement 10)
    "drafted"   the modeler's edit: status, what changed (from the twin's check), warnings, one-run preview, diff
  After a draft, "Run full simulation" runs the twin (nominal / do nothing / re-planned) and shows the results.

  The LLM calls are slow (one to several minutes), so each one runs once inside a spinner and its result is kept in
  session_state; Streamlit's reruns never repeat a call.

  Not built yet (shown as notes on the page): the skeptic review, the orchestrator's commit, the interpreter.
  The full simulation runs the twin's command line in a subprocess, which is what the orchestrator will do.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]          # repository root (digital_twin)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.config import settings  # noqa: E402
from agents.llm import LLMError, LLMUnavailable  # noqa: E402
from agents.modeler import Modeler, save_result, slug  # noqa: E402
from twin.schema import load_dataset  # noqa: E402

# Where drafts, templates and runs go (git-ignored). TWIN_WORK lets tests use a temporary folder.
WORK = Path(os.environ.get("TWIN_WORK", ROOT / "work"))
DATASETS = {"Brunel (medium)": "datasets/medium-brunel", "Small example": "datasets/small",
            "SupplyGraph (medium)": "datasets/medium-supplygraph"}
MAX_CLARIFY_ROUNDS = 4                               # hard cap on question rounds, as in the command line
LABELS = {"nominal": "Normal conditions", "do_nothing": "Disruption, no re-plan", "recovery": "Disruption, re-planned"}
STATUS = {   # plain-language meaning of the modeler's statuses
    "ready_for_review": ("success", "The model change passed all automatic checks."),
    "check_failed": ("error", "The modeler could not produce a change that passes the checks."),
    "infeasible": ("error", "No feasible plan exists under this disruption. It is reported, not relaxed."),
    "cannot_express": ("warning", "This disruption needs a change to the base model (developer review)."),
    "llm_unavailable": ("error", "The language model service is not reachable right now."),
}
CHANGE_LINE = re.compile(r"^(?P<f>.+?)\[(?P<key>[^\]]*)\] periods (?P<per>.+?): (?P<a>.+) -> (?P<b>.+)$")

st.set_page_config(page_title="Disruption Recovery Planner", page_icon="🚚", layout="wide")


# ---------------------------------------------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------------------------------------------
def reset() -> None:
    for k in list(st.session_state):
        if k != "dataset_label":
            del st.session_state[k]
    st.session_state.update(stage="describe", report="", answers=[], parse=None, template=None, result=None,
                            run=None, log=[], timings={})


if "stage" not in st.session_state:
    reset()
S = st.session_state


def say(role: str, text: str) -> None:
    """Add a message to the conversation shown on the page."""
    S.log.append((role, text))


def timed(label: str, fn, *args, **kw):
    t0 = time.time()
    try:
        return fn(*args, **kw)
    finally:
        S.timings[label] = round(time.time() - t0, 1)


# ---------------------------------------------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def dataset_tables(path: str):
    """Supplier and product tables for the sidebar, so a user can see the names the data uses."""
    net = load_dataset(ROOT / path)
    unit = {1: "day", 7: "week"}.get(int(net.period_days), f"{net.period_days:g}-day period")
    sup = pd.DataFrame([{"ID": s, "Name": d["name"], "Location": d["region"] or d["country"],
                         "Capacity per " + unit: d["total_capacity"]} for s, d in net.suppliers.items()])
    makers = {}
    for (s, p) in net.offers:
        makers.setdefault(p, []).append(s)
    prod = pd.DataFrame([{"ID": p, "Name": d["name"], "Made by": ", ".join(makers.get(p, []))}
                         for p, d in net.products.items()])
    return sup, prod, net.params["horizon_periods"], unit


def changes_table(lines: list[str]) -> pd.DataFrame:
    """Turn the check's change lines ("offer_capacity[S2,P1] periods 3-8: 80 -> 40") into a table."""
    rows = []
    for ln in lines:
        m = CHANGE_LINE.match(ln)
        if m:
            rows.append({"What": m["f"].replace("_", " "), "Where": m["key"], "Periods": m["per"],
                         "Before": m["a"], "After": m["b"]})
        else:
            rows.append({"What": ln, "Where": "", "Periods": "", "Before": "", "After": ""})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
# Agent calls (each runs once; results stay in session_state)
# ---------------------------------------------------------------------------------------------------------------
def run_parse() -> None:
    mod = Modeler(work=WORK)
    with st.spinner("The modeler is reading your description. This usually takes 1 to 3 minutes..."):
        try:
            res = timed(f"understanding (round {len(S.answers) + 1})", mod.parse, S.report, ROOT / S.dataset,
                        answers=S.answers, previous_template=S.template)
        except (LLMUnavailable, LLMError) as e:
            say("assistant", f"The language model could not be reached: {e}")
            S.stage = "describe" if not S.answers else "clarify"
            return
    S.parse, S.template = res, res.template
    if res.status == "needs_clarification":
        if len(S.answers) >= MAX_CLARIFY_ROUNDS:
            say("assistant", "I still cannot pin the disruption down after several rounds. Please start over with a "
                             "more detailed description.")
            S.stage = "stopped"
            return
        say("assistant", "I need a bit more information before I change anything:\n\n"
            + "\n".join(f"- {q}" for q in res.questions))
        S.stage = "clarify"
    else:
        say("assistant", "Here is how I understood the disruption. Please review it in the pop-up.")
        S.stage = "confirm"


def run_draft() -> None:
    mod = Modeler(work=WORK)
    with st.spinner("The modeler is changing the planning model and the simulation, then the automatic checks run. "
                    "This usually takes 1 to 3 minutes..."):
        res = timed("model change and checks", mod.draft, S.template, ROOT / S.dataset)
    save_result(res)
    S.result = res
    kind, text = STATUS.get(res.status, ("info", res.status))
    say("assistant", f"{text} {res.message}")
    S.stage = "drafted"


def run_simulation() -> None:
    res = S.result
    out = WORK / "runs" / Path(S.dataset).name / Path(res.draft_folder).parent.name / "sim_results.json"
    cmd = [sys.executable, "-m", "twin.cli", "run", "--dataset", str(ROOT / S.dataset),
           "--scenario", res.draft_folder, "--out", str(out)]
    with st.spinner("Simulating normal conditions, doing nothing, and re-planning (several runs each)..."):
        t0 = time.time()
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        S.timings["full simulation"] = round(time.time() - t0, 1)
    if p.returncode != 0:
        S.run = {"error": (p.stderr or p.stdout)[-3000:]}
        return
    S.run = {"path": str(out), "results": json.loads(out.read_text()), "png": str(out.with_name("twin_results.png"))}


# ---------------------------------------------------------------------------------------------------------------
# Approval pop-up (requirement 2 and 10)
# ---------------------------------------------------------------------------------------------------------------
@st.dialog("Please confirm the disruption", width="large")
def confirm_dialog() -> None:
    res = S.parse
    st.markdown("This is how the modeler understood your description. Nothing has been changed yet.")
    st.info(res.confirmation_text)
    if res.assumptions:
        st.markdown("**Points to confirm explicitly:**\n" + "\n".join(f"- {a}" for a in res.assumptions))
    if res.findings:
        with st.expander("What the automatic checks removed from the modeler's reading"):
            st.markdown("\n".join(f"- {f}" for f in res.findings))
    with st.expander("Technical template (template.json)"):
        st.json(res.template)
    c1, c2 = st.columns(2)
    if c1.button("Approve", type="primary", use_container_width=True):
        S.template = res.template
        out = WORK / "templates" / f"{slug(res.template.get('disruption_name') or 'disruption')}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res.template, indent=2) + "\n")
        say("user", "Approved.")
        S.stage = "drafting"
        st.rerun()
    correction = st.text_input("Or describe what is wrong:", key="correction")
    if c2.button("Send correction", use_container_width=True, disabled=not correction.strip()):
        S.answers.append(correction.strip())
        say("user", correction.strip())
        S.stage = "parsing"
        st.rerun()


# ---------------------------------------------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------------------------------------------
with st.sidebar:
    st.header("Setup")
    locked = S.stage != "describe"
    label = st.selectbox("Supply chain", list(DATASETS), key="dataset_label", disabled=locked,
                         help="Which company data to plan on. Locked once a disruption is being handled.")
    S.dataset = DATASETS[label]
    sup, prod, H, unit = dataset_tables(S.dataset)
    st.caption(f"Plan covers {H} {unit}s. Say when the disruption happens in {unit}s.")
    with st.expander(f"Suppliers ({len(sup)})"):
        st.dataframe(sup, hide_index=True, use_container_width=True)
    with st.expander(f"Products ({len(prod)})"):
        st.dataframe(prod, hide_index=True, use_container_width=True)
    cfg = settings()
    st.divider()
    st.caption("Language model: " + ("connected (key set)" if cfg.api_key else "**no API key**: add VT_ARC_API_KEY "
                                                                               "to .env"))
    if S.timings:
        st.caption("Time taken: " + " · ".join(f"{k} {v:g} s" for k, v in S.timings.items()))
    if st.button("Start over", use_container_width=True):
        reset()
        st.rerun()


# ---------------------------------------------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------------------------------------------
st.title("Disruption Recovery Planner")
steps = ["Describe", "Clarify", "Approve", "Model change", "Simulate"]
current = {"describe": 0, "parsing": 0, "clarify": 1, "confirm": 2, "drafting": 3, "drafted": 3,
           "stopped": 1}[S.stage] + (1 if S.stage == "drafted" and S.run else 0)
st.caption("  →  ".join(f"**{s}**" if i == current else s for i, s in enumerate(steps)))

for role, text in S.log:
    with st.chat_message(role):
        st.markdown(text)

# ---- 1. describe
if S.stage == "describe":
    if not settings().api_key:
        st.warning("No language model key found. Add VT_ARC_API_KEY to the .env file in the repository folder.")
    report = st.text_area("Describe the disruption in your own words",
                          placeholder="For example: PLANT03 is completely shut down for all of its products from "
                                      "day 15 to day 28, counting days from 1.", height=120)
    if st.button("Send to the modeler", type="primary", disabled=not report.strip()):
        S.report = report.strip()
        say("user", S.report)
        S.stage = "parsing"
        st.rerun()

# ---- parse (after a report, an answer or a correction)
if S.stage == "parsing":
    run_parse()
    st.rerun()

# ---- 2. clarify
if S.stage == "clarify":
    with st.form("answer", clear_on_submit=True):
        ans = st.text_area("Your answer", height=80)
        if st.form_submit_button("Send answer", type="primary") and ans.strip():
            S.answers.append(ans.strip())
            say("user", ans.strip())
            S.stage = "parsing"
            st.rerun()

# ---- 3. approve
if S.stage == "confirm":
    confirm_dialog()
    if st.button("Review and approve", type="primary"):     # reopens the pop-up if it was closed
        st.rerun()

# ---- 4. model change
if S.stage == "drafting":
    run_draft()
    st.rerun()

if S.stage == "drafted":
    res = S.result
    kind, text = STATUS.get(res.status, ("info", res.status))
    getattr(st, kind)(f"**{text}**  {res.message}")
    st.caption("Not built yet: the skeptic's independent review and the orchestrator's commit. This change has passed "
               "the automatic checks only.")
    rep = res.check_report or {}
    ch = rep.get("changes") or {}

    t1, t2, t3, t4 = st.tabs(["What changed", "Checks", "Preview (1 simulation)", "Code changes"])
    with t1:
        st.markdown("**What the planner will assume**")
        st.dataframe(changes_table(ch.get("planner_parameters", [])), hide_index=True, use_container_width=True)
        st.markdown("**What really happens in the simulation**")
        st.dataframe(changes_table(ch.get("world_parameters", [])), hide_index=True, use_container_width=True)
        if ch.get("belief_vs_truth"):
            st.warning("The planner's belief differs from what really happens:")
            st.dataframe(changes_table(ch["belief_vs_truth"]), hide_index=True, use_container_width=True)
        with st.expander("Approved disruption (template.json)"):
            st.json(res.template)
    with t2:
        st.markdown(f"Model: `{res.model}` · attempts: {len(res.attempts)}")
        for a in res.attempts:
            errs = a.guard_errors + a.check_errors
            st.markdown(f"- Attempt {a.number}: " + ("passed" if a.ok else f"{len(errs)} problem(s)")
                        + "".join(f"\n    - {e[:300]}" for e in errs[:6]))
        for w in rep.get("warnings", []):
            st.warning(w)
        for f in res.findings:
            st.info(f)
        for e in rep.get("errors", []):
            st.error(e)
    with t3:
        tr = rep.get("test_run") or {}
        if tr and not tr.get("failed"):
            st.dataframe(pd.DataFrame([{"Scenario": LABELS.get(k, k), "Demand served": f"{v['fill_rate']:.1%}",
                                        "Lost units": round(v["lost_units"], 1),
                                        "Total cost": f"{v['overall_cost']:,.0f}"}
                                       for k, v in tr.items() if isinstance(v, dict)]),
                         hide_index=True, use_container_width=True)
            st.caption("One simulation run, from the automatic check. Run the full simulation for averages.")
        elif tr.get("failed"):
            st.error("The test simulation failed.")
            if tr.get("conflicting_constraints"):
                st.markdown("Conflicting constraints: " + ", ".join(tr["conflicting_constraints"]))
    with t4:
        st.code(res.diff or "(no changes)", language="diff")
        st.caption(f"Draft folder: {res.draft_folder}")

    # ---- 5. simulate
    st.divider()
    if res.status == "ready_for_review":
        if st.button("Run full simulation", type="primary", disabled=bool(S.run and "results" in S.run)):
            run_simulation()
            st.rerun()
    if S.run and "error" in S.run:
        st.error("The simulation failed:")
        st.code(S.run["error"])
    if S.run and "results" in S.run:
        r = S.run["results"]
        sc = r["scenarios"]
        st.subheader("Results")
        st.caption(f"Average of {sc['nominal']['runs']} simulation runs per scenario, each with the same random demand.")
        cols = st.columns(3)
        for col, k in zip(cols, ("nominal", "do_nothing", "recovery")):
            s = sc[k]
            ref = sc["do_nothing"] if k == "recovery" else None
            col.markdown(f"**{LABELS[k]}**")
            col.metric("Demand served", f"{s['fill_rate_mean']:.1%}",
                       None if ref is None else f"{(s['fill_rate_mean'] - ref['fill_rate_mean']) * 100:+.1f} pts vs no re-plan")
            col.metric("Lost units", f"{s['lost_demand_units_mean']:,.0f}",
                       None if ref is None else f"{s['lost_demand_units_mean'] - ref['lost_demand_units_mean']:+,.0f}",
                       delta_color="inverse")
            col.metric("Total cost", f"{s['overall_cost_mean']:,.0f}",
                       None if ref is None else f"{s['overall_cost_mean'] - ref['overall_cost_mean']:+,.0f}",
                       delta_color="inverse")
        if Path(S.run["png"]).exists():
            st.image(S.run["png"], use_column_width=True)
        st.download_button("Download sim_results.json", json.dumps(r, indent=2), file_name="sim_results.json",
                           mime="application/json")
        st.caption("Not built yet: the interpreter's explanation and follow-up questions. Every number above comes "
                   f"from {S.run['path']}.")

if S.stage == "stopped":
    st.info("Use **Start over** in the sidebar to try again.")
