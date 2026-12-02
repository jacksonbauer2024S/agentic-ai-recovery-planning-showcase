"""Streamlit interface: describe a disruption in plain language, approve how it was understood, see the model change.

Run from the repository root:   streamlit run ui/app.py

HOW TO READ THIS FILE
  The page is a small state machine kept in st.session_state["stage"]:
    "describe"  text box for the disruption report (requirement 2)
    "clarify"   the modeler asked questions (it never assumes missing values, requirement 6); the user answers
    "confirm"   a pop-up shows the confirmation text written by code and the template; approve or correct
                (requirement 10)
    "drafted"   the modeler's edit failed before review: status, check errors, diff
    "reviewing" the bounded modeler/skeptic loop is running
    "reviewed"  the loop finished: the skeptic approved or rejected the draft
  After approval, "Run full simulation" runs the twin (nominal / do nothing / re-planned) and shows the results.
  Two more tabs show the selected supply chain: its data tables, and a network picture (ui/data_views.py) in
  which the suppliers changed by the current draft are marked.

  The LLM calls and the simulation are slow (seconds to minutes). Each one runs as a background job (a thread), so
  the page itself finishes at once: after "Approve" the pop-up closes and the main page shows the approved
  disruption and a live timer. The timer is a fragment that reruns every second (`job_progress`); when the job is
  done it hands the result to the job's finish function and reruns the page. Jobs start only from button clicks,
  so a rerun never starts a call twice.

  Not built yet (shown as notes on the page): the orchestrator's commit and the interpreter.
  The full simulation runs the twin's command line in a subprocess, which is what the orchestrator will do.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]          # repository root (digital_twin)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.config import settings  # noqa: E402
from agents.llm import LLMError, LLMUnavailable  # noqa: E402
from agents.modeler import Modeler, slug  # noqa: E402
from agents.review import review_and_revise, save_review  # noqa: E402
from agents.skeptic import Skeptic  # noqa: E402
from twin.schema import load_dataset  # noqa: E402
from ui.data_views import (apply_column_filters, changed_suppliers, data_tables, filter_table,  # noqa: E402
                           is_number_column, network_chart, network_frames, settings_table)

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
    "llm_unavailable": ("error", "The language model could not be reached or returned no usable reply."),
    "environment_error": ("error", "The checks cannot run: the Python environment that started the app is "
                                   "missing required packages."),
}
REVIEW_STATUS = {
    "approved": ("success", "The independent skeptic approved the model change."),
    "rejected": ("error", "The skeptic rejected the model change; its objections are below."),
    "check_failed": ("error", "The modeler could not produce a change that passes the checks."),
    "infeasible": ("error", "No feasible plan exists under this disruption. It is reported, not relaxed."),
    "cannot_express": ("warning", "This disruption needs a change to the base model (developer review)."),
    "llm_unavailable": ("error", "The language model could not be reached or returned no usable reply."),
    "invalid": ("error", "The skeptic's reply could not be validated; nothing was approved."),
    "environment_error": ("error", "The checks cannot run: the Python environment is missing required packages."),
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
                            review=None, run=None, log=[], timings={}, job=None, approved_at=None)


if "stage" not in st.session_state:
    reset()
S = st.session_state


def say(role: str, text: str) -> None:
    """Add a message to the conversation shown on the page."""
    S.log.append((role, text))


def clock(seconds: float) -> str:
    """84.2 -> '1:24'."""
    m, sec = divmod(int(seconds), 60)
    return f"{m}:{sec:02d}"


# ---------------------------------------------------------------------------------------------------------------
# Background jobs with a live timer
# ---------------------------------------------------------------------------------------------------------------
@st.cache_resource
def _executor() -> ThreadPoolExecutor:
    """One thread pool for the whole server; jobs never call Streamlit themselves."""
    return ThreadPoolExecutor(max_workers=4, thread_name_prefix="agent-job")


def start_job(name: str, label: str, on_done, fn, *args, **kw) -> None:
    """Run fn(*args, **kw) in the background; on_done(future) runs on the page once it finishes."""
    S.job = {"name": name, "label": label, "on_done": on_done, "start": time.time(),
             "future": _executor().submit(fn, *args, **kw)}


@st.fragment(run_every=1)
def job_progress() -> None:
    """Live timer while a job runs (this fragment alone reruns every second); hands over the result when done."""
    job = S.get("job")
    if not job:
        return
    elapsed = time.time() - job["start"]
    fut: Future = job["future"]
    if not fut.done():
        since = f"  ·  {clock(time.time() - S.approved_at)} since approval" if S.approved_at else ""
        st.info(f"⏱ **{clock(elapsed)}** elapsed  ·  {job['label']}{since}")
        return
    S.timings[job["name"]] = round(elapsed, 1)
    S.job = None
    job["on_done"](fut)
    st.rerun()                 # the whole page, to show the result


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


def column_controls(df: pd.DataFrame, table: str) -> tuple[list[str], dict]:
    """The "Columns" panel of one data table: which columns to show, and filters on any column.
    Returns (columns to show, filters for data_views.apply_column_filters)."""
    cols = list(df.columns)
    with st.expander("Columns: show, hide and filter", expanded=False):
        c1, c2 = st.columns(2)
        show = c1.multiselect("Show columns", cols, default=cols, key=f"show_{table}",
                              placeholder="Choose columns")
        by = c2.multiselect("Filter on columns", cols, key=f"by_{table}", placeholder="Choose a column to filter")
        filters: dict = {}
        for col in by:
            s, key = df[col], f"f_{table}_{col}"
            if is_number_column(s):
                lo, hi = s.min(), s.max()
                if lo == hi:
                    st.caption(f"{col}: every row has {lo:g}.")
                    continue
                if pd.api.types.is_integer_dtype(s):
                    rng = st.slider(col, int(lo), int(hi), (int(lo), int(hi)), key=key)
                else:
                    rng = st.slider(col, float(lo), float(hi), (float(lo), float(hi)), key=key)
                empty = True
                if s.isna().any():
                    empty = st.checkbox(f"Also show rows with no {col} value (for example, no limit)", value=True,
                                        key=f"{key}_empty")
                filters[col] = (rng[0], rng[1], empty)
            else:
                values = sorted(s.dropna().astype(str).unique())
                if len(values) <= 200:
                    filters[col] = st.multiselect(col, values, key=key, placeholder=f"All values of {col}")
                else:
                    filters[col] = st.text_input(f"{col} contains", key=key)
    return (show or cols), filters


# ---------------------------------------------------------------------------------------------------------------
# Agent calls (each runs once; results stay in session_state)
# ---------------------------------------------------------------------------------------------------------------
def start_parse() -> None:
    """Send the report (plus any answers or corrections) to the modeler."""
    mod = Modeler(work=WORK)
    start_job(f"understanding (round {len(S.answers) + 1})",
              "The modeler is reading your description (usually 1 to 3 minutes).", finish_parse,
              mod.parse, S.report, ROOT / S.dataset, answers=list(S.answers), previous_template=S.template)
    S.stage = "parsing"


def finish_parse(fut: Future) -> None:
    try:
        res = fut.result()
    except (LLMUnavailable, LLMError) as e:
        say("assistant", f"The language model could not be reached: {e}")
        S.stage = "describe" if not S.answers else "clarify"
        return
    except Exception as e:                    # any other failure is reported, never hidden (requirement 8)
        say("assistant", f"Reading the description failed: {type(e).__name__}: {e}")
        S.stage = "stopped"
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


def start_review() -> None:
    mod, skeptic = Modeler(work=WORK), Skeptic()
    start_job("model change and independent review",
              "The modeler is changing the model and checks it; then the skeptic reviews it. If the skeptic "
              "rejects a draft, the modeler gets one fresh round with its objections (usually a few minutes).",
              finish_review, review_and_revise, mod, skeptic, S.template, ROOT / S.dataset)
    S.stage = "reviewing"


def finish_review(fut: Future) -> None:
    try:
        review = fut.result()
    except Exception as e:
        say("assistant", f"The model change or review failed: {type(e).__name__}: {e}")
        S.stage = "stopped"
        return
    save_review(review)
    S.review, S.result = review, review.result
    kind, text = REVIEW_STATUS.get(review.status, ("info", review.status))
    say("assistant", f"{text} {review.message}")
    S.stage = "reviewed" if review.status in ("approved", "rejected", "invalid") else "drafted"


def start_simulation() -> None:
    res = S.result
    out = WORK / "runs" / Path(S.dataset).name / Path(res.draft_folder).parent.name / "sim_results.json"
    cmd = [sys.executable, "-m", "twin.cli", "run", "--dataset", str(ROOT / S.dataset),
           "--scenario", res.draft_folder, "--out", str(out)]
    S.sim_out = str(out)
    start_job("full simulation", "Simulating normal conditions, doing nothing, and re-planning (several runs each).",
              finish_simulation, subprocess.run, cmd, cwd=ROOT, capture_output=True, text=True)


def finish_simulation(fut: Future) -> None:
    try:
        p = fut.result()
    except Exception as e:
        S.run = {"error": f"{type(e).__name__}: {e}"}
        return
    if p.returncode != 0:
        S.run = {"error": (p.stderr or p.stdout)[-3000:]}
        return
    out = Path(S.sim_out)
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
        S.approved_at = time.time()
        start_review()
        st.rerun()             # finishes at once: the pop-up closes and the main page shows the timer
    correction = st.text_input("Or describe what is wrong:", key="correction")
    if c2.button("Send correction", use_container_width=True, disabled=not correction.strip()):
        S.answers.append(correction.strip())
        say("user", correction.strip())
        start_parse()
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
        st.caption("Time taken: " + " · ".join(f"{k} {clock(v)}" for k, v in S.timings.items()))
    if st.button("Start over", use_container_width=True):
        reset()
        st.rerun()


# ---------------------------------------------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------------------------------------------
st.title("Disruption Recovery Planner")
tab_plan, tab_data, tab_net = st.tabs(["Planner", "Supply chain data", "Network"])


@st.cache_resource(show_spinner=False)
def network(path: str):
    return load_dataset(ROOT / path)


# ---- Planner tab: describe -> clarify -> approve -> model change -> independent review -> simulate
with tab_plan:
    steps = ["Describe", "Clarify", "Approve", "Model change", "Independent review", "Simulate"]
    current = {"describe": 0, "parsing": 0, "clarify": 1, "confirm": 2, "drafting": 3, "drafted": 3,
               "reviewing": 4, "reviewed": 4, "stopped": 1}[S.stage]
    current += (1 if S.stage in ("drafted", "reviewed") and S.run else 0)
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
            start_parse()
            st.rerun()

    # ---- parse running (after a report, an answer or a correction)
    if S.stage == "parsing":
        job_progress()

    # ---- 2. clarify
    if S.stage == "clarify":
        with st.form("answer", clear_on_submit=True):
            ans = st.text_area("Your answer", height=80)
            if st.form_submit_button("Send answer", type="primary") and ans.strip():
                S.answers.append(ans.strip())
                say("user", ans.strip())
                start_parse()
                st.rerun()

    # ---- 3. approve
    if S.stage == "confirm":
        confirm_dialog()
        if st.button("Review and approve", type="primary"):     # reopens the pop-up if it was closed
            st.rerun()

    # ---- 4. model change + independent review
    if S.stage in ("drafting", "reviewing", "drafted", "reviewed") and S.parse is not None:
        st.success("**Approved disruption:** " + S.parse.confirmation_text)

    if S.stage in ("drafting", "reviewing"):
        job_progress()

    if S.stage in ("drafted", "reviewed"):
        res, review = S.result, S.review
        if review is not None:
            kind, text = REVIEW_STATUS.get(review.status, ("info", review.status))
        else:
            kind, text = STATUS.get(res.status, ("info", res.status))
        getattr(st, kind)(f"**{text}**  {res.message}")
        st.caption("Not built yet: the orchestrator's commit and the interpreter.")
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

        if review is not None:
            st.subheader("Independent review")
            sk = review.skeptic
            if sk is None:
                st.info(review.message)
            else:
                st.caption(f"Skeptic model: `{sk.model or 'not called'}` · rounds: {sk.rounds}")
                v = sk.verdict
                if v is not None:
                    st.markdown(v.summary)
                    if v.objections:
                        st.dataframe(pd.DataFrame([{
                            "Severity": o.severity, "Category": o.category.replace("_", " "),
                            "Objection": o.message, "Evidence": ", ".join(o.evidence_refs),
                            "Suggested fix": o.suggested_fix} for o in v.objections]),
                            hide_index=True, use_container_width=True)
                    if v.warning_judgments:
                        st.markdown("**Deterministic-check warnings reviewed**")
                        st.dataframe(pd.DataFrame([{"Warning": j.id, "Judgment": j.judgment, "Reason": j.reason}
                                                   for j in v.warning_judgments]),
                                     hide_index=True, use_container_width=True)
                    if v.residual_risks:
                        st.markdown("**Residual risks**\n" + "\n".join(f"- {r}" for r in v.residual_risks))
                if len(review.history) > 1:
                    with st.expander("Review rounds"):
                        for step in review.history:
                            st.markdown(f"- Round {step.round}: **{step.skeptic.status}** — {step.skeptic.message}")
                with st.expander("Reviewed model versions (sha256)"):
                    st.json(sk.reviewed_files)

        # ---- 5. simulate (only after the skeptic approves)
        st.divider()
        timing_keys = ("model change and independent review", "full simulation")
        done = [f"{k} {clock(S.timings[k])}" for k in timing_keys if k in S.timings]
        if done:
            st.caption("⏱ Time taken since approval: " + " · ".join(done)
                       + f"  ·  total {clock(sum(S.timings[k] for k in timing_keys if k in S.timings))}")
        approved = bool(review is not None and review.status == "approved" and res.status == "ready_for_review")
        if approved:
            running = bool(S.job)
            if st.button("Run full simulation", type="primary",
                         disabled=running or bool(S.run and "results" in S.run)):
                start_simulation()
                st.rerun()
            if running:
                job_progress()
        elif review is not None and review.status in ("rejected", "invalid", "llm_unavailable"):
            st.info("The recovery plan will not be simulated until the skeptic approves.")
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


# ---- Supply chain data tab
with tab_data:
    net = network(S.dataset)
    st.caption(f"{label}: {len(net.suppliers)} suppliers, {len(net.products)} products, "
               f"{len(net.warehouses)} customers / warehouses, {len(net.routes())} routes.")
    with st.expander("Filters", expanded=True):
        f1, f2, f3, f4 = st.columns([1, 1, 1, 1])
        f_sup = f1.multiselect("Suppliers", sorted(net.suppliers), key="data_sup", placeholder="All suppliers")
        f_prod = f2.multiselect("Products", sorted(net.products), key="data_prod", placeholder="All products")
        f_cust = f3.multiselect("Customers / warehouses", sorted(net.warehouses), key="data_cust",
                                placeholder="All customers")
        f_text = f4.text_input("Search any column", key="data_search", placeholder="e.g. PORT04")
        st.caption("Filters apply to every table that has that column (for example, the supplier filter does not "
                   "change the Products table).")
    tables = data_tables(net)
    names = list(tables) + ["Settings"]
    for sub, name in zip(st.tabs(names), names):
        with sub:
            if name == "Settings":
                st.dataframe(settings_table(net), hide_index=True, use_container_width=True)
                continue
            full = tables[name]
            show, col_filters = column_controls(full, name)
            df = apply_column_filters(filter_table(full, f_sup, f_prod, f_cust, f_text), col_filters)[show]
            st.caption(f"{len(df):,} of {len(full):,} rows · {len(show)} of {len(full.columns)} columns")
            st.dataframe(df, hide_index=True, use_container_width=True)
            st.download_button(f"Download these rows (CSV)", df.to_csv(index=False),
                               file_name=f"{Path(S.dataset).name}_{name.lower().replace(' / ', '_').replace(' ', '_')}.csv",
                               mime="text/csv", key=f"dl_{name}")
    notes = ROOT / S.dataset / "ASSUMPTIONS.md"
    if notes.exists():
        with st.expander("Where this data came from (ASSUMPTIONS.md)"):
            st.markdown(notes.read_text())

# ---- Network tab
with tab_net:
    net = network(S.dataset)
    changes = (S.result.check_report or {}).get("changes") if S.result is not None else None
    hi = changed_suppliers(changes, net)
    leads = sorted({ln["lead"] for ln in net.lanes.values()})
    with st.expander("Filters", expanded=True):
        g1, g2, g3 = st.columns(3)
        n_prod = g1.multiselect("Products", sorted(net.products), key="net_prod", placeholder="All products",
                                help="A route exists when a supplier offers the product, has a lane to the "
                                     "customer, and the customer needs it.")
        n_sup = g2.multiselect("Suppliers", sorted(net.suppliers), key="net_sup", placeholder="All suppliers")
        n_cust = g3.multiselect("Customers / warehouses", sorted(net.warehouses), key="net_cust",
                                placeholder="All customers")
        h1, h2 = st.columns([2, 1])
        lead_range = (h1.select_slider("Lead time", options=leads, value=(leads[0], leads[-1]), key="net_lead")
                      if len(leads) > 1 else None)
        changed_only = h2.checkbox("Only suppliers changed by the current draft", key="net_changed",
                                   disabled=not hi, help="Available after the modeler has drafted a change.")
    nodes, edges = network_frames(net, set(n_prod), hi, set(n_sup), set(n_cust), lead_range, changed_only)
    k_sup, k_cust = (nodes["kind"] == "Supplier").sum(), (nodes["kind"] != "Supplier").sum()
    st.markdown(f"**{k_sup}** suppliers · **{k_cust}** customers / warehouses · **{len(edges)}** lanes"
                + (f"  \nChanged by the current draft (red): {', '.join(sorted(hi))}" if hi else ""))
    unit = {1: "day", 7: "week"}.get(int(net.period_days), "period")
    if edges.empty:
        st.info("No routes match these filters.")
    else:
        st.altair_chart(network_chart(nodes, edges, unit), use_container_width=True)
        st.caption("Left: suppliers, sized by capacity. Right: customers / warehouses, sized by mean demand of the "
                   "selected products. Lines are lanes, coloured by lead time; hover for details.")
        with st.expander(f"Lanes shown ({len(edges)})"):
            st.dataframe(edges[["supplier", "customer", "lead", "transport", "products"]].rename(columns={
                "supplier": "From supplier", "customer": "To", "lead": f"Lead time ({unit}s)",
                "transport": "Transport cost per unit", "products": "Products"}), hide_index=True,
                use_container_width=True)
    if len(n_prod) == 1:
        product = n_prod[0]
        offers = [{"Supplier": s, "Unit price": o["price"], "Capacity": o["capacity"],
                   "Supplier total capacity": net.suppliers[s]["total_capacity"]}
                  for (s, p), o in net.offers.items() if p == product]
        st.markdown(f"**Who can supply {product}**")
        st.dataframe(pd.DataFrame(offers), hide_index=True, use_container_width=True)
