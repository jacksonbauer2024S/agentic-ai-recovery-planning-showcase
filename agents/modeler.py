"""The MODELER agent: the only agent that changes the model, and only through agents/operations.py.

HOW TO READ THIS FILE
  It does the modeler's three jobs in the architecture's sequence diagram:

  Modeler.parse(report, dataset, answers=, previous_template=)          steps 2-3 and 22
      LLM reads the user's words -> deterministic checks (every value must be quoted from the user, every ID
      must exist) -> ParseResult: questions to ask, or a template and a plain-language text for the approval
      pop-up. Nothing is assumed: anything unquoted or unknown becomes a question (HITL, mitigation 13).

  Modeler.draft(template, dataset, round=, objections=)                  steps 6-7 and 11
      for attempt in 1..MODELER_MAX_ATTEMPTS:
          LLM proposes function edits (prompt rebuilt from files each time, mitigation 4)
          operations.build_draft: guards (allowed functions, signatures, no unknown IDs, no I/O) -> folder
          twin.check: compile, signatures, every parameter evaluated, value checks, one test simulation
          + relaxation guard (no capacity raised / price cut unless approved) and scope findings
          ok -> ModelerResult(status="ready_for_review"); otherwise the exact errors go into the next prompt
      An infeasible model is reported, never loosened (rule 3 of AGENT_GUIDE.md).

  What it never does: run the full simulation, commit to git, or write outside work/drafts/. Those belong to
  the orchestrator (single writer, mitigation 14), which promotes an approved draft folder into
  scenarios/<dataset>/<name>/ on its own branch.

The LLM is injected (`llm=`), so tests run with agents.llm.FakeLLM and the orchestrator can pass any client.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
import time
from pathlib import Path

from twin import models as twin_models
from twin.check import check as twin_check

from . import operations as ops
from .config import ROOT, settings as load_settings
from .dataset_context import DatasetContext
from .llm import LLMClient, LLMError, LLMUnavailable, _Base
from .prompts import draft_messages, parse_messages
from .schemas import (Attempt, DisruptionTemplate, DraftReply, ModelerResult, ParseReply, ParseResult,
                      TEMPLATE_FIELDS)

WORK = ROOT / "work"
LOSS_TYPES = {"capacity_loss", "outage"}
REQUIRED = ("disruption_name", "description", "start_period", "end_period", "disruption_type")
NEEDS = {  # extra fields a disruption type cannot be modeled without
    "capacity_loss": ("supplier_id", "impact_pct"), "outage": ("supplier_id",),
    "lane_closure": ("supplier_id", "warehouse_id"), "shipping_delay": ("supplier_id",),
    "demand_change": ("impact_pct",), "price_change": ("impact_pct",),
    "stock_loss": ("warehouse_id",), "warehouse_capacity_loss": ("warehouse_id", "impact_pct"),
}
KEYWORDS = {"start_period": ("start", "begin", "when", "period", "week", "day", "date"),
            "end_period": ("end", "until", "how long", "last", "period", "week", "day", "duration"),
            "supplier_id": ("supplier", "plant", "vendor"), "product_id": ("product", "item", "sku", "famil"),
            "warehouse_id": ("warehouse", "storage", "customer", "location"),
            "impact_pct": ("%", "percent", "how much", "impact", "capacity", "size"),
            "disruption_type": ("type", "kind", "what happened")}
WRITTEN_BY_MODEL = {"disruption_name", "description"}       # the agent's own wording, confirmed by the user
CHECK_MODULES = ("simpy", "SupplyNetPy", "highspy", "numpy", "scipy", "pandas")


def _missing_check_modules() -> list[str]:
    """Modules the automatic check needs; a wrong Python environment must fail once, not once per attempt."""
    return [m for m in CHECK_MODULES if importlib.util.find_spec(m) is None]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w%.\-]+", " ", str(s).lower())).strip()


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:60] or "disruption"


class Modeler:
    def __init__(self, llm: _Base | None = None, max_attempts: int | None = None, work: Path = WORK):
        self._llm = llm
        cfg = load_settings()
        self.max_attempts = max_attempts or cfg.modeler_max_attempts
        self.parse_retries = cfg.parse_max_retries
        self.work = Path(work)

    @property
    def llm(self) -> _Base:
        if self._llm is None:
            self._llm = LLMClient("modeler")
        return self._llm

    # =========================================================================================================
    # Steps 2-3: read the disruption report
    # =========================================================================================================
    def parse(self, report: str, dataset: str | Path, answers: list[str] | None = None,
              previous_template: dict | None = None) -> ParseResult:
        ctx = DatasetContext.load(dataset)
        source = " ".join([report] + list(answers or []))
        msgs = parse_messages(report, ctx.summary(), answers, previous_template, ctx.match(source))
        reply = self.llm.chat_json(msgs, ParseReply, retries=self.parse_retries)
        return self._check_parse(reply, ctx, source, previous_template)

    def _check_parse(self, r: ParseReply, ctx: DatasetContext, source: str,
                     previous: dict | None) -> ParseResult:
        H = ctx.net.params["horizon_periods"]
        src = _norm(source)
        f = {k: r.fields.get(k) for k in TEMPLATE_FIELDS}
        prev = {**(previous or {}), **((previous or {}).get("details") or {})}
        for k in TEMPLATE_FIELDS:                       # confirmed earlier and not mentioned now: keep it
            if f[k] is None and prev.get(k) is not None:
                f[k] = prev[k]
                r.quotes.setdefault(k, "(confirmed earlier)")
        missing, questions, findings = list(dict.fromkeys(r.missing)), list(r.questions), []

        def drop(k: str, why: str, q: str | None = None):
            if f.get(k) is not None:
                findings.append(f"{k}={f[k]!r} removed: {why}")
            f[k] = None
            if k not in missing:
                missing.append(k)
            if q and q not in questions:
                questions.append(q)

        # 1. every value must come from the user's words (no assumptions)
        for k in TEMPLATE_FIELDS:
            if f[k] is None or k in WRITTEN_BY_MODEL or k in ("supplier_id", "product_id", "warehouse_id",
                                                               "disruption_type"):
                continue
            if k == "known_from_period" and f[k] == f["start_period"]:
                continue                                # the default: the planner learns when it starts
            q = r.quotes.get(k, "")
            if q != "(confirmed earlier)" and (not q or _norm(q) not in src):
                drop(k, "not stated in the user's words", f"What is the {k.replace('_', ' ')}? (I could not find it in your description.)")

        # 2. IDs must exist and must come from a mention in the user's words
        kinds = {"supplier_id": "supplier", "product_id": "product", "warehouse_id": "warehouse"}
        ent_by_id = {e.id: e for e in r.entities}
        for k, kind in kinds.items():
            v = f[k]
            if v is None:
                continue
            if v not in ctx.ids[kind]:
                drop(k, f"{v} is not a {kind} in the dataset", f"Which {kind} do you mean? ({v} is not in the data.)")
                continue
            e = ent_by_id.get(v)
            if r.quotes.get(k) != "(confirmed earlier)" and (e is None or _norm(e.mention) not in src):
                drop(k, "no mention in the user's words resolves to it", f"Which {kind} is affected?")
        for mention, ids in r.candidates.items():
            if len(ids) > 1 and not any(mention in q for q in questions):
                questions.append(f"'{mention}' could be {', '.join(ids)}: which one?")
        entities = [e for e in r.entities if e.id in ctx.all_ids and _norm(e.mention) in src]

        # 3. values must be usable by the twin
        for k in ("start_period", "end_period", "known_from_period"):
            if f[k] is not None:
                try:
                    f[k] = int(f[k])
                    if not 0 <= f[k] < H:
                        drop(k, f"outside periods 0-{H - 1}", f"The data covers periods 0-{H - 1}; which period for {k.replace('_', ' ')}?")
                except (TypeError, ValueError):
                    drop(k, "not a whole period number", f"Which period is the {k.replace('_', ' ')}?")
        if f["start_period"] is not None and f["end_period"] is not None and f["end_period"] < f["start_period"]:
            drop("end_period", "ends before it starts", "The end comes before the start: which periods are affected?")
        if f["impact_pct"] is not None:
            try:
                f["impact_pct"] = float(f["impact_pct"])
                if f["disruption_type"] in LOSS_TYPES and not 0 < f["impact_pct"] <= 100:
                    drop("impact_pct", "a loss must be between 0 and 100%", "How much capacity is lost (in %)?")
            except (TypeError, ValueError):
                drop("impact_pct", "not a number", "How big is the impact (in %)?")
        if f["disruption_type"] == "outage" and f["impact_pct"] is None:
            f["impact_pct"] = 100.0

        # 4. what a template of this type cannot do without
        for k in REQUIRED + NEEDS.get(f["disruption_type"] or "", ()):
            if f.get(k) in (None, "") and k not in missing:
                missing.append(k)
                if not any(k.replace("_", " ") in q.lower() for q in questions):
                    questions.append(f"What is the {k.replace('_', ' ')}?")
        # only fields this type of disruption needs can block (the LLM tends to over-ask, e.g. a warehouse for
        # a supplier loss); product_id may block because "all products" must come from the user
        needed = set(REQUIRED) | set(NEEDS.get(f["disruption_type"] or "", ())) | {"product_id"}
        missing = [k for k in missing if f.get(k) in (None, "") and k in needed]
        ambiguous = [m for m, ids in r.candidates.items() if len(ids) > 1
                     and not any(f.get(k) in ids for k in kinds)]
        words = {k: KEYWORDS.get(k, (k.replace("_", " "),)) for k in missing}
        questions = [q for q in questions
                     if any(w in q.lower() for k in missing for w in words[k])
                     or any(m.lower() in q.lower() for m in ambiguous)]
        for k in missing:                              # every blocking field has a question
            if not any(w in q.lower() for q in questions for w in words[k]):
                questions.append(f"What is the {k.replace('_', ' ')}?")

        template = {"disruption_name": f["disruption_name"], "description": f["description"],
                    "start_period": f["start_period"], "end_period": f["end_period"],
                    "known_from_period": f["known_from_period"],
                    "details": {k: f[k] for k in ("disruption_type", "supplier_id", "product_id", "warehouse_id",
                                                  "impact_pct", "location")}}
        ready = not missing and not ambiguous
        return ParseResult(status="ready_for_confirmation" if ready else "needs_clarification",
                           template=template, questions=questions, assumptions=r.assumptions, entities=entities,
                           findings=findings, confirmation_text=self.confirmation_text(template, ctx, r.assumptions),
                           model=getattr(self.llm, "model", ""))

    @staticmethod
    def confirmation_text(t: dict, ctx: DatasetContext, assumptions: list[str]) -> str:
        """Built by code from the template (no LLM wording or arithmetic), for the approval pop-up."""
        d = t.get("details") or {}
        n = ctx.net
        days = n.params.get("period_length_days", 1)
        unit = "week" if days == 7 else "day"

        def who(i, table):
            r = table.get(i) or {}
            extra = ", ".join(str(x) for x in (r.get("name"), r.get("country")) if x and x != i)
            return f"{i} ({extra})" if extra else str(i)

        parts = [f"Disruption: {t.get('disruption_name') or '?'} ({d.get('disruption_type') or 'type ?'})."]
        if d.get("supplier_id"):
            parts.append(f"Supplier: {who(d['supplier_id'], n.suppliers)}.")
        parts.append(f"Product: {who(d['product_id'], n.products)}." if d.get("product_id") else
                     "Product: all products of the supplier." if d.get("supplier_id") else "")
        if d.get("warehouse_id"):
            parts.append(f"Warehouse: {who(d['warehouse_id'], n.warehouses)}.")
        if d.get("impact_pct") is not None:
            parts.append(f"Impact: {d['impact_pct']:g}% lost.")
        a, b = t.get("start_period"), t.get("end_period")
        if a is not None and b is not None:
            parts.append(f"When: periods {a}-{b} ({unit}s {a + 1}-{b + 1} counting from 1).")
        kf = t.get("known_from_period")
        parts.append(f"The planner learns of it in period {kf if kf is not None else a}.")
        if assumptions:
            parts.append("Please confirm: " + "; ".join(assumptions))
        return " ".join(p for p in parts if p)

    # =========================================================================================================
    # Steps 6-7 and 11: draft the model changes for a confirmed template
    # =========================================================================================================
    def draft(self, template: dict, dataset: str | Path, round: int = 1,
              objections: list[str] | None = None, name: str | None = None) -> ModelerResult:
        dataset = Path(dataset).resolve()
        ctx = DatasetContext.load(dataset)
        H = ctx.net.params["horizon_periods"]
        tpl = DisruptionTemplate.model_validate(template).to_json_dict()
        folder = self.work / "drafts" / dataset.name / (name or slug(tpl["disruption_name"])) / f"round_{round}"
        base = dict(dataset=str(dataset), template=tpl, draft_folder=str(folder), round=round)
        missing = _missing_check_modules()
        if missing:
            return ModelerResult(status="environment_error", **base, message=(
                "The automatic check cannot run in the Python environment that started the app: missing "
                f"{', '.join(missing)}. Install requirements.txt there, or run with the project's virtual "
                f"environment (for example: source .venv/bin/activate). Interpreter: {sys.executable}"))
        problems = twin_models.template_problems(tpl, H)
        if problems:
            return ModelerResult(status="check_failed", message="; ".join(problems), **base)

        d = tpl.get("details") or {}
        focus_ids = {v for v in (d.get("supplier_id"), d.get("product_id"), d.get("warehouse_id")) if v}
        focus_ids |= {i for i in ctx.all_ids if re.search(rf"(?<![A-Za-z0-9]){re.escape(i)}(?![A-Za-z0-9])",
                                                          tpl["description"])}
        summary, focus = ctx.summary(), ctx.focus(focus_ids)
        attempts: list[Attempt] = []
        previous, problems, warnings = None, None, None
        rep: dict = {}
        result_findings: list[str] = []
        for n in range(1, self.max_attempts + 1):
            msgs = draft_messages(tpl, focus, summary, objections=objections, previous=previous,
                                  problems=problems, warnings=warnings)
            try:
                reply = self.llm.chat_json(msgs, DraftReply, retries=self.parse_retries)
            except LLMUnavailable as e:
                return ModelerResult(status="llm_unavailable", message=str(e), attempts=attempts, **base)
            except LLMError as e:
                attempts.append(Attempt(number=n, edits=[], guard_errors=[f"unusable LLM reply: {e}"]))
                previous, problems, warnings = None, [f"your reply could not be read: {e}"], None
                continue
            self._log_notes(folder, n, reply)
            if reply.cannot_express:
                return ModelerResult(status="cannot_express", attempts=attempts, model=self.llm.model,
                                     message="The modeler says this disruption needs a change to the base model "
                                             f"(developer review): {reply.cannot_express}", **base)
            att = Attempt(number=n, edits=reply.edits, data_rows=reply.data_rows)
            attempts.append(att)
            if not reply.edits and not reply.data_rows:
                att.guard_errors = ["the draft changes nothing"]
            else:
                att.guard_errors = ops.build_draft(folder, dataset, tpl, reply.edits, reply.data_rows, ctx.all_ids)
            previous = reply.model_dump(exclude={"notes"})
            if att.guard_errors:
                problems, warnings = att.guard_errors, None
                continue

            rep = self._run_check(dataset, folder)
            relax = ops.relaxation_findings(rep, tpl)
            result_findings = relax + ops.scope_findings(rep, tpl, ctx.all_ids)
            att.check_errors = list(rep.get("errors", [])) + relax
            att.check_warnings = list(rep.get("warnings", []))
            att.ok = rep.get("ok", False) and not relax
            if att.ok:
                return ModelerResult(status="ready_for_review", check_report=rep, diff=ops.unified_diff(folder),
                                     findings=result_findings, attempts=attempts, model=self.llm.model,
                                     message=f"Draft passed all deterministic checks on attempt {n}; ready for the skeptic.",
                                     **base)
            infeasible = any("InfeasibleModel" in e for e in rep.get("errors", []))
            if infeasible and any(e.function == "extra_constraints" for e in reply.edits):
                conflict = (rep.get("test_run") or {}).get("conflicting_constraints")
                return ModelerResult(status="infeasible", check_report=rep, diff=ops.unified_diff(folder),
                                     findings=result_findings, attempts=attempts, model=self.llm.model,
                                     message=("No feasible plan exists under the confirmed rule; it is reported, "
                                              f"not relaxed. Conflicting constraints: {conflict}"), **base)
            problems, warnings = att.check_errors, att.check_warnings

        return ModelerResult(status="check_failed", check_report=rep,
                             diff=ops.unified_diff(folder) if folder.exists() else "", findings=result_findings,
                             attempts=attempts, model=getattr(self.llm, "model", ""),
                             message=f"No draft passed the checks in {self.max_attempts} attempts; open problems: "
                                     + "; ".join((problems or [])[:5]), **base)

    def revise(self, previous: ModelerResult, objections: list[str]) -> ModelerResult:
        """Step 11: the skeptic rejected the draft; draft again with its objections (fresh prompt, next round)."""
        return self.draft(previous.template, previous.dataset, round=previous.round + 1, objections=objections,
                          name=Path(previous.draft_folder).parent.name)

    # ---- helpers
    @staticmethod
    def _run_check(dataset: Path, folder: Path) -> dict:
        try:
            return twin_check(dataset, folder)
        except Exception as e:                    # the check itself crashing is reported like a failed check
            return {"ok": False, "errors": [f"check crashed: {type(e).__name__}: {e}"], "warnings": []}

    def _log_notes(self, folder: Path, n: int, reply: DraftReply) -> None:
        """The modeler's reasoning is kept for developers, outside the scenario folder (the skeptic never gets it)."""
        log = folder.parent / "modeler_log.jsonl"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "round": folder.name, "attempt": n,
                                 "notes": reply.notes, "cannot_express": reply.cannot_express,
                                 "functions": [f"{e.file}:{e.function}" for e in reply.edits]}) + "\n")


def save_result(res: ModelerResult) -> Path:
    """Write the result next to the draft folder (not inside it: the twin's check allows only model files there)."""
    out = Path(res.draft_folder).with_suffix(".result.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(res.model_dump_json(indent=2))
    return out
