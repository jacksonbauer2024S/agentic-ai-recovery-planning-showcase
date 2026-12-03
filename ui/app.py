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
  The results section is tabbed (Summary, By product & customer, Over time, Suppliers & orders); its derived
  metrics and charts live in ui/results_views.py. Two more tabs show the selected supply chain: its data tables,
  and a network picture (ui/data_views.py) in which the suppliers changed by the current draft are marked.

  The LLM calls and the simulation are slow (seconds to minutes). Each one runs as a background job (a thread), so
  the page itself finishes at once: after "Approve" the pop-up closes and the main page shows the approved
  disruption and a live timer. The timer is a fragment that reruns every second (`job_progress`); when the job is
  done it hands the result to the job's finish function and reruns the page. Jobs start only from button clicks,
  so a rerun never starts a call twice.

  After a run, the Interpreter agent explains the results in plain language and answers follow-up questions.
  Its explanation is grounded in sim_results.json: every number is cited to a deterministic fact. What-if
  questions that ask for a new plan are sent back to the modeler instead.
  The sidebar keeps the pipeline position, the approved disruption, and a compact results/interpreter view
  visible while the user reads the full page.
  Not built yet: the orchestrator's commit.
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
from agents.interpreter import Interpreter, save_interpretation  # noqa: E402
from agents.llm import LLMError, LLMUnavailable  # noqa: E402
from agents.modeler import Modeler, slug  # noqa: E402
from agents.review import review_and_revise, save_review  # noqa: E402
from agents.skeptic import Skeptic  # noqa: E402
from twin.schema import load_dataset  # noqa: E402
from ui import results_views as rv  # noqa: E402
from ui.data_views import (changed_suppliers, data_tables, filter_table, network_chart,  # noqa: E402
                           network_frames, settings_table)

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
                            review=None, run=None, log=[], timings={}, job=None, approved_at=None,
                            interpretation=None, qa=[], pending_question=None)


if "stage" not in st.session_state:
    reset()
S = st.session_state

STEPS = ["Describe", "Clarify", "Approve", "Model change", "Independent review", "Simulate"]
STAGE_INDEX = {"describe": 0, "parsing": 0, "clarify": 1, "confirm": 2, "drafting": 3, "drafted": 3,
               "reviewing": 4, "reviewed": 4, "stopped": 1}


def stage_index() -> int:
    """0-based position in STEPS; a finished simulation moves past the review step."""
    current = STAGE_INDEX[S.stage]
    return current + (1 if S.stage in ("drafted", "reviewed") and S.run else 0)


def inject_styles() -> None:
    """Readable dark-theme typography and clear card-like separation between sections."""
    st.markdown("""
<style>
  :root {
      --ink: #f5f5f3;
      --muted: #d4d4cf;
      --line: rgba(255, 255, 255, 0.18);
      --panel: rgba(255, 255, 255, 0.055);
  }
  .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1500px; }
  [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li {
      font-size: 1.12rem; line-height: 1.7; color: var(--ink);
  }
  [data-testid="stMarkdownContainer"] strong { color: #ffffff; }
  [data-testid="stCaptionContainer"] p { font-size: 1.08rem; line-height: 1.6; color: var(--muted); }
  h1 { font-size: 2.65rem !important; line-height: 1.15 !important; color: #ffffff !important; }
  h2 { font-size: 1.9rem !important; line-height: 1.25 !important; color: #ffffff !important; }
  h3 { font-size: 1.5rem !important; line-height: 1.3 !important; color: #ffffff !important; }
  h4 { font-size: 1.25rem !important; line-height: 1.35 !important; color: #f0f0ec !important; }
  [data-testid="stExpander"] {
      border: 1px solid var(--line) !important;
      border-radius: 12px !important;
      background: var(--panel) !important;
      padding: 0.35rem 0.65rem 0.65rem !important;
  }
  [data-testid="stExpander"] summary { font-size: 1.08rem; font-weight: 600; color: var(--ink); }
  [data-testid="stMetric"] {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 0.9rem 1rem;
  }
  [data-testid="stMetricLabel"] p { font-size: 1.05rem; color: var(--muted); }
  [data-testid="stMetricValue"] { font-size: 2rem; color: var(--ink); }
  [data-testid="stChatMessage"] {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 0.7rem 0.9rem;
  }
  [data-testid="stAlert"] p { font-size: 1.08rem; line-height: 1.6; }
  [data-testid="stTabs"] [data-baseweb="tab-panel"] {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 0 12px 12px 12px;
      padding: 1rem 1.1rem;
  }
  button[data-baseweb="tab"] { font-size: 1.05rem !important; }
  [data-testid="stVerticalBlock"] { gap: 1rem; }
  section[data-testid="stSidebar"] h2,
  section[data-testid="stSidebar"] h3 {
      border-bottom: 1px solid var(--line);
      padding-bottom: 0.35rem;
  }
  section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { font-size: 1.05rem; }
  section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { font-size: 1.05rem; }
</style>
""", unsafe_allow_html=True)


inject_styles()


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


def submit_report() -> None:
    """Button callback: start parsing before the form is rendered again (no stale widgets)."""
    report = S.get("report_text", "").strip()
    if not report:
        return
    S.report = report
    say("user", report)
    start_parse()


def submit_answer() -> None:
    """Form callback: start parsing the user's clarification before the next page run."""
    answer = S.get("answer_text", "").strip()
    if not answer:
        return
    S.answers.append(answer)
    say("user", answer)
    start_parse()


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
    S.interpretation, S.qa = None, []          # a new run gets a fresh explanation


def start_explain() -> None:
    interp = Interpreter(work=WORK)
    start_job("interpreter explanation",
              "The interpreter is reading the simulation results and writing a plain-language explanation.",
              finish_explain, interp.explain, S.run["path"], S.result.draft_folder)


def finish_explain(fut: Future) -> None:
    try:
        res = fut.result()
    except (LLMUnavailable, LLMError) as e:
        say("assistant", f"The interpreter could not be reached: {e}")
        return
    except Exception as e:
        say("assistant", f"The explanation failed: {type(e).__name__}: {e}")
        return
    S.interpretation = res
    save_interpretation(res, S.run["path"], WORK)
    say("assistant", "**Interpreter:** " + (res.headline or res.message))


def start_ask(question: str) -> None:
    interp = Interpreter(work=WORK)
    history = [{"question": q, "answer": a.headline} for q, a in S.get("qa", [])]
    S.pending_question = question
    start_job("interpreter answer", "The interpreter is answering your follow-up question.", finish_ask,
              interp.answer, question, S.run["path"], S.result.draft_folder, history)


def finish_ask(fut: Future) -> None:
    try:
        res = fut.result()
    except (LLMUnavailable, LLMError) as e:
        say("assistant", f"The interpreter could not be reached: {e}")
        S.pending_question = None
        return
    except Exception as e:
        say("assistant", f"The answer failed: {type(e).__name__}: {e}")
        S.pending_question = None
        return
    question = S.pending_question or ""
    S.qa.append((question, res))
    S.pending_question = None
    save_interpretation(res, S.run["path"], WORK)


def render_interpretation(res) -> None:
    if res.status == "needs_modeler":
        st.info(res.message or "This question asks for a change; it belongs to the modeler.")
        return
    if res.fallback:
        st.warning("The interpreter model was unavailable or its reply could not be validated. This summary "
                   "was built directly from the simulation results.")
    if res.headline:
        st.markdown(f"**{res.headline}**")
    for claim in res.claims:
        refs = ", ".join(f"`{r}`" for r in claim.evidence_refs)
        st.markdown(f"- {claim.text}" + (f" _(evidence: {refs})_" if refs else ""))
    if res.caveats:
        st.markdown("#### Limitations")
        for caveat in res.caveats:
            st.markdown(f"- {caveat}")
    if res.evidence:
        with st.expander("Evidence used (from sim_results.json)"):
            for ref, text in res.evidence.items():
                st.markdown(f"**[{ref}]** {text}")
    if res.follow_up_questions:
        st.markdown("**Possible next questions:** " + " · ".join(res.follow_up_questions[:4]))


def interpreter_panel(prefix: str = "main") -> None:
    """Explanation, evidence and follow-up questions; the sidebar and main page share this panel."""
    llm_ready = bool(settings().api_key)
    if not llm_ready:
        st.warning("No language model key is set, so a new explanation cannot be generated. "
                   "Add VT_ARC_API_KEY to the .env file in the repository folder.")
    if S.get("interpretation") is None:
        if st.button("Explain these results", type="primary", key=f"{prefix}_explain_results",
                     disabled=bool(S.job) or not llm_ready):
            start_explain()
            st.rerun()
    else:
        render_interpretation(S.interpretation)
        if st.button("Explain again", key=f"{prefix}_explain_again", disabled=bool(S.job) or not llm_ready):
            start_explain()
            st.rerun()
    for question, answer in S.get("qa", []):
        st.markdown(f"**You asked:** {question}")
        render_interpretation(answer)
    with st.form(f"{prefix}_interpreter_question", clear_on_submit=True):
        question = st.text_input("Ask about this recovery plan", key=f"{prefix}_interp_question")
        if st.form_submit_button("Ask the interpreter",
                                 disabled=bool(S.job) or not llm_ready) and question.strip():
            start_ask(question.strip())
            st.rerun()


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
    st.caption(f"{len(sup)} suppliers · {len(prod)} products · {H} {unit}s planned")

    st.divider()
    st.subheader("Pipeline")
    current = stage_index()
    rows = []
    for i, name in enumerate(STEPS):
        if i < current:
            rows.append(f"<span style='color:#6ee7a8'>✓</span> {name}")
        elif i == current:
            rows.append(f"<span style='color:#7db7ff'>●</span> **{name}**")
        else:
            rows.append(f"<span style='color:#b8b8b1'>○</span> {name}")
    st.markdown("  \n".join(rows), unsafe_allow_html=True)

    if S.parse is not None:
        st.divider()
        st.subheader("Approved disruption" if S.approved_at else "Proposed disruption")
        st.markdown(S.parse.confirmation_text)
        if S.parse.assumptions:
            with st.expander(f"Points to confirm ({len(S.parse.assumptions)})"
                             if not S.approved_at else f"What you confirmed ({len(S.parse.assumptions)})"):
                for assumption in S.parse.assumptions:
                    st.markdown(f"- {assumption}")

    if S.run and "results" in S.run:
        st.divider()
        st.subheader("Interpreter / Results")
        sidebar_results, sidebar_interpreter = st.tabs(["Results", "Interpreter"])
        with sidebar_results:
            result_scenarios = S.run["results"]["scenarios"]
            for key in rv.SCENARIO_ORDER:
                st.metric(rv.SCENARIO_LABELS[key], f"{result_scenarios[key]['fill_rate_mean']:.1%}",
                          help="Demand served")
            avoided = (S.run["results"].get("comparison") or {}).get(
                "lost_demand_units_avoided_vs_do_nothing")
            if avoided is not None:
                st.markdown(f"**Lost units avoided vs no re-plan:** {avoided:,.0f}")
        with sidebar_interpreter:
            interpreter_panel("sidebar")

    st.divider()
    with st.expander("Technical details"):
        cfg = settings()
        st.caption("Language model: " + ("connected (key set)" if cfg.api_key else
                                         "**no API key**: add VT_ARC_API_KEY to .env"))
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
    current = stage_index()
    steps = []
    for i, name in enumerate(STEPS):
        if i < current:
            steps.append(f"<span style='color:#6ee7a8'>{i + 1}. {name}</span>")
        elif i == current:
            steps.append(f"<b style='color:#7db7ff'>{i + 1}. {name}</b>")
        else:
            steps.append(f"<span style='color:#b8b8b1'>{i + 1}. {name}</span>")
    st.markdown("<div style='font-size:1.15rem;line-height:1.8'>" + " &nbsp;→&nbsp; ".join(steps) + "</div>",
                unsafe_allow_html=True)

    if len(S.log) > 4:
        with st.expander("Earlier messages"):
            for role, text in S.log[:-4]:
                with st.chat_message(role):
                    st.markdown(text)
        recent = S.log[-4:]
    else:
        recent = S.log
    for role, text in recent:
        with st.chat_message(role):
            st.markdown(text)

    # ---- 1. describe
    if S.stage == "describe":
        with st.container(border=True):
            st.markdown("#### Describe the disruption")
            if not settings().api_key:
                st.warning("No language model key found. Add VT_ARC_API_KEY to the .env file in the "
                           "repository folder.")
            report = st.text_area("Describe the disruption in your own words", key="report_text",
                                  placeholder="For example: PLANT03 is completely shut down for all of its products "
                                              "from day 15 to day 28, counting days from 1.", height=140)
            st.button("Send to the modeler", type="primary", disabled=not report.strip(), on_click=submit_report)

    # ---- parse running (after a report, an answer or a correction)
    if S.stage == "parsing":
        job_progress()

    # ---- 2. clarify
    if S.stage == "clarify":
        with st.container(border=True):
            st.markdown("#### Answer the modeler's questions")
            with st.form("answer", clear_on_submit=True):
                st.text_area("Your answer", height=100, key="answer_text")
                st.form_submit_button("Send answer", type="primary", on_click=submit_answer)

    # ---- 3. approve
    if S.stage == "confirm":
        confirm_dialog()
        if st.button("Review and approve", type="primary"):     # reopens the pop-up if it was closed
            st.rerun()

    # ---- 4. model change + independent review
    if S.stage in ("drafting", "reviewing", "drafted", "reviewed") and S.parse is not None:
        with st.container(border=True):
            st.success("**Approved disruption:** " + S.parse.confirmation_text)
            if S.parse.assumptions or S.parse.findings:
                with st.expander("What you approved"):
                    if S.parse.assumptions:
                        st.markdown("#### Points you confirmed")
                        for assumption in S.parse.assumptions:
                            st.markdown(f"- {assumption}")
                    if S.parse.findings:
                        st.markdown("#### What the automatic checks removed")
                        for finding in S.parse.findings:
                            st.markdown(f"- {finding}")

    if S.stage in ("drafting", "reviewing"):
        job_progress()

    if S.stage in ("drafted", "reviewed"):
        res, review = S.result, S.review
        if review is not None:
            kind, text = REVIEW_STATUS.get(review.status, ("info", review.status))
        else:
            kind, text = STATUS.get(res.status, ("info", res.status))
        getattr(st, kind)(f"**{text}**  {res.message}")
        rep = res.check_report or {}
        ch = rep.get("changes") or {}

        with st.expander("Model change and review details", expanded=False):
            t1, t2, t3, t4 = st.tabs(["What changed", "Checks", "Preview (1 simulation)", "Code changes"])
            with t1:
                st.markdown("#### What the planner will assume")
                st.dataframe(changes_table(ch.get("planner_parameters", [])), hide_index=True, use_container_width=True)
                st.markdown("#### What really happens in the simulation")
                st.dataframe(changes_table(ch.get("world_parameters", [])), hide_index=True, use_container_width=True)
                if ch.get("belief_vs_truth"):
                    st.warning("The planner's belief differs from what really happens:")
                    st.dataframe(changes_table(ch["belief_vs_truth"]), hide_index=True, use_container_width=True)
                st.markdown("**Approved disruption (template.json)**")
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
                            st.markdown("#### Deterministic-check warnings reviewed")
                            st.dataframe(pd.DataFrame([{"Warning": j.id, "Judgment": j.judgment, "Reason": j.reason}
                                                       for j in v.warning_judgments]),
                                         hide_index=True, use_container_width=True)
                        if v.residual_risks:
                            st.markdown("#### Residual risks")
                            st.markdown("\n".join(f"- {r}" for r in v.residual_risks))
                    if len(review.history) > 1:
                        st.markdown("**Review rounds**")
                        for step in review.history:
                            st.markdown(f"- Round {step.round}: **{step.skeptic.status}** — {step.skeptic.message}")
                    st.markdown("**Reviewed model versions (sha256)**")
                    st.json(sk.reviewed_files)

        # ---- 5. simulate (only after the skeptic approves)
        with st.container(border=True):
            st.markdown("#### Simulate")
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
                if running and not (S.job and S.job["name"].startswith("interpreter")):
                    job_progress()
            elif review is not None and review.status in ("rejected", "invalid", "llm_unavailable"):
                st.info("The recovery plan will not be simulated until the skeptic approves.")
            if S.run and "error" in S.run:
                st.error("The simulation failed:")
                st.code(S.run["error"])
        if S.run and "results" in S.run:
            r = S.run["results"]
            sc = r["scenarios"]
            unit = rv.period_unit(r)
            kpi = rv.recovery_kpis(r)
            comp = r.get("comparison") or {}
            template = r["disruption_template"]
            start, end = int(template["start_period"]), int(template["end_period"])

            st.divider()
            st.subheader("Results")
            st.caption(f"{label} · disruption in periods {start}-{end} · average of {sc['nominal']['runs']} "
                       "runs per scenario")

            cards = st.columns(3)
            for col, k in zip(cards, rv.SCENARIO_ORDER):
                s = sc[k]
                ref = {"nominal": None, "do_nothing": sc["nominal"], "recovery": sc["do_nothing"]}[k]
                ref_name = {"do_nothing": "normal", "recovery": "no re-plan"}.get(k, "")
                col.markdown(f"**{rv.SCENARIO_LABELS[k]}**")
                col.metric("Demand served", f"{s['fill_rate_mean']:.1%}",
                           None if ref is None else
                           f"{(s['fill_rate_mean'] - ref['fill_rate_mean']) * 100:+.1f} pts vs {ref_name}")
                col.metric("Lost units", f"{s['lost_demand_units_mean']:,.0f}",
                           None if ref is None else
                           f"{s['lost_demand_units_mean'] - ref['lost_demand_units_mean']:+,.0f} vs {ref_name}",
                           delta_color="inverse")
                col.metric("Total cost", f"${s['overall_cost_mean']:,.0f}",
                           None if ref is None else
                           f"${s['overall_cost_mean'] - ref['overall_cost_mean']:+,.0f} vs {ref_name}",
                           delta_color="inverse")

            def back_to_normal(k: str) -> str:
                value = kpi["time_to_normal"][k]
                if value is None:
                    return "not back to normal within the horizon"
                if value == 0:
                    return "back to normal immediately after the disruption"
                return f"back to normal {value} {unit}{'' if value == 1 else 's'} after the disruption"

            message = (f"**Recovery:** re-planned is {back_to_normal('recovery')}; "
                       f"no re-plan is {back_to_normal('do_nothing')}.")
            better = (kpi["time_to_normal"]["recovery"] is not None
                      and (kpi["time_to_normal"]["do_nothing"] is None
                           or kpi["time_to_normal"]["recovery"] < kpi["time_to_normal"]["do_nothing"]))
            (st.success if better else st.info)(
                message + f" Normal baseline: {kpi['threshold']:,.1f} lost units per {unit}.")

            tab_summary, tab_service, tab_time, tab_supply = st.tabs(
                ["Summary", "By product & customer", "Over time", "Suppliers & orders"])

            with tab_summary:
                with st.expander("Key terms", expanded=False):
                    st.markdown(
                        "- **Demand served (fill rate):** share of customer demand met from stock; the rest is lost.\n"
                        "- **Lost units:** demand the warehouses could not serve. Lost sales, not backorders.\n"
                        "- **Refused units:** orders the plan placed that the suppliers could not confirm.\n"
                        "- **Total cost:** purchase and transport + holding + lost-sale penalty.\n"
                        "- **Run range (5-95%):** spread of total cost across simulation runs; overlapping ranges "
                        "mean the difference is within noise.\n"
                        "- **Normal baseline:** 95th percentile of lost units under normal conditions.\n"
                        "- **Back to normal:** periods after the disruption until lost units return to the normal "
                        "baseline and stay there.\n"
                        "- **Re-planned / no re-plan:** the recovery scenario vs keeping the original plan.")
                left, right = st.columns(2)
                with left:
                    st.markdown("#### Total cost and run-to-run range")
                    chart = rv.cost_chart(rv.cost_frame(r))
                    if chart is not None:
                        st.altair_chart(chart, use_container_width=True)
                    st.caption("Bars: run average. Whiskers: 5th-95th percentile across runs. "
                               + ("The ranges overlap, so the cost difference vs no re-plan is within run-to-run "
                                  "noise." if rv.cost_ranges_overlap(r) else
                                  "The ranges do not overlap, so the cost difference is larger than run-to-run "
                                  "noise."))
                with right:
                    st.markdown("#### What re-planning changed")
                    avoided = comp.get("lost_demand_units_avoided_vs_do_nothing")
                    fill_change = comp.get("fill_rate_change_vs_do_nothing")
                    cost_change = comp.get("overall_cost_change_vs_do_nothing")
                    cost_vs_normal = comp.get("overall_cost_change_vs_nominal")
                    if avoided is not None:
                        st.markdown(f"- Lost units avoided vs no re-plan: **{avoided:,.0f}**")
                    if fill_change is not None:
                        st.markdown(f"- Demand served: **{fill_change * 100:+.1f} pts** vs no re-plan")
                    if cost_change is not None:
                        word = "saving" if cost_change < 0 else "extra cost"
                        st.markdown(f"- Total cost vs no re-plan: **${abs(cost_change):,.0f} {word}**")
                    if cost_vs_normal is not None:
                        word = "above" if cost_vs_normal > 0 else "below"
                        st.markdown(f"- Total cost vs normal conditions: **${abs(cost_vs_normal):,.0f} {word}**")

                    headline = pd.DataFrame([
                        {"Scenario": rv.SCENARIO_LABELS[k],
                         "Demand served": f"{sc[k]['fill_rate_mean']:.1%}",
                         "Lost units": f"{sc[k]['lost_demand_units_mean']:,.0f}",
                         "Purchase cost": f"${sc[k]['purchase_cost_mean']:,.0f}",
                         "Holding cost": f"${sc[k]['holding_cost_mean']:,.0f}",
                         "Lost-sale penalty": f"${sc[k]['lost_demand_cost_mean']:,.0f}",
                         "Total cost": f"${sc[k]['overall_cost_mean']:,.0f}"}
                        for k in rv.SCENARIO_ORDER])
                    with st.expander("All headline numbers"):
                        st.dataframe(headline, hide_index=True, use_container_width=True)
                with st.expander("Five-panel dashboard", expanded=True):
                    if Path(S.run["png"]).exists():
                        st.image(S.run["png"], use_column_width=True)
                    else:
                        st.caption("Dashboard figure not found.")
                with st.expander("Run details and downloads"):
                    st.caption(f"Results file: `{S.run['path']}`")
                    st.download_button("Download sim_results.json", json.dumps(r, indent=2),
                                       file_name="sim_results.json", mime="application/json")

            with tab_service:
                st.caption("Further right means more demand served. Hover a dot for exact values.")
                products, warehouses = st.columns(2)
                with products:
                    chart = rv.fill_rate_chart(rv.fill_rate_frame(r, "product"), "Demand served by product")
                    if chart is not None:
                        st.altair_chart(chart, use_container_width=True)
                    with st.expander("Product table"):
                        st.dataframe(rv.fill_rate_table(r, "product"), hide_index=True, use_container_width=True)
                with warehouses:
                    chart = rv.fill_rate_chart(rv.fill_rate_frame(r, "warehouse"),
                                               "Demand served by customer / warehouse")
                    if chart is not None:
                        st.altair_chart(chart, use_container_width=True)
                    with st.expander("Customer / warehouse table"):
                        st.dataframe(rv.fill_rate_table(r, "warehouse"), hide_index=True,
                                     use_container_width=True)

            with tab_time:
                st.markdown("#### Demand over time: served vs lost")
                scenario = st.radio("Scenario", rv.SCENARIO_ORDER,
                                    format_func=lambda k: rv.SCENARIO_LABELS[k], horizontal=True,
                                    index=rv.SCENARIO_ORDER.index("recovery"), key="result_flow_scenario")
                chart = rv.flow_chart(rv.flow_frame(r, scenario), start, end, unit)
                if chart is not None:
                    st.altair_chart(chart, use_container_width=True)
                st.caption("Stacked area: served vs lost. Dashed line: total demand. Shaded band: disruption.")
                st.markdown("#### Orders refused by suppliers")
                refused = rv.refused_frame(r)
                if refused.empty:
                    st.info("No orders were refused in any scenario.")
                else:
                    chart = rv.refused_chart(refused, start, end, unit)
                    if chart is not None:
                        st.altair_chart(chart, use_container_width=True)
                    st.caption("Orders suppliers could not confirm. No re-plan keeps original orders; the re-plan reacts.")

            with tab_supply:
                mix, order, changed = rv.supplier_mix_frame(r)
                st.markdown("#### Who supplies the units")
                chart = rv.supplier_mix_chart(mix, order)
                if chart is not None:
                    st.altair_chart(chart, use_container_width=True)
                st.caption("Share of units received. * = changed by the disruption; small suppliers grouped.")
                st.markdown("#### Order plan over time")
                suppliers = sorted({s for k in rv.SCENARIO_ORDER
                                    for s in (sc[k].get("units_received_by_supplier") or {})})
                if r.get("orders_first_run") and suppliers:
                    default = changed[0] if changed and changed[0] in suppliers else suppliers[0]
                    supplier = st.selectbox("Supplier", suppliers, index=suppliers.index(default),
                                            key="result_order_supplier")
                    chart = rv.orders_chart(rv.orders_frame(r, supplier), start, end, unit)
                    if chart is not None:
                        st.altair_chart(chart, use_container_width=True)
                    st.caption("Accepted orders in simulation run 1. Headline results average all runs.")
                    with st.expander("Ordered vs received by supplier"):
                        st.dataframe(rv.ordered_vs_received_frame(r), hide_index=True, use_container_width=True)
                        st.caption("Received units average all runs; ordered units are run 1 only.")
                else:
                    st.info("Order detail is not available in this result file.")

            st.divider()
            with st.container(border=True):
                st.subheader("Interpreter")
                st.caption("Plain-language explanation grounded in sim_results.json. Ask about the logic here; "
                           "plan changes go to the modeler.")
                interpreter_panel("main")
                if S.job and S.job["name"].startswith("interpreter"):
                    job_progress()

    if S.stage == "stopped":
        st.info("Use **Start over** in the sidebar to try again.")


# ---- Supply chain data tab
with tab_data:
    net = network(S.dataset)
    st.caption(f"{label}: {len(net.suppliers)} suppliers, {len(net.products)} products, "
               f"{len(net.warehouses)} customers / warehouses, {len(net.routes())} routes.")
    with st.expander("Filters"):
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
            df = filter_table(full, f_sup, f_prod, f_cust, f_text)
            st.caption(f"{len(df):,} of {len(full):,} rows")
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
    with st.expander("Filters"):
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
