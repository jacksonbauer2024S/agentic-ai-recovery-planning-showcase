"""The INTERPRETER agent: read-only, evidence-grounded explanation of a sim_results.json run.

HOW TO READ THIS FILE
  Interpreter.explain(run, scenario_dir=None)      one explanation of the finished run
  Interpreter.answer(question, run, ...)           a follow-up answer about the same run

  The LLM never sees raw megabytes of simulation output and never chooses the numbers. `results_facts`
  builds a fact sheet with stable ids (T1, C1, S1, K1, ...) and named metrics (cost_change, lost_units, ...).
  The prompt carries that sheet (and optionally the base/modified model text), and the reply is validated:
    - every cited id must exist;
    - a claim with numbers must name the metrics it uses, and every number must match them;
    - the claim must mention the metric's topic and any entity embedded in its name (units_received[S1]);
    - direction words must agree with the metric's sign (negative change = lower/fewer/saving);
    - identifier-looking tokens must match a real dataset id shape (PLANT99 is rejected, CO2 is not).
  A failed reply is re-asked (bounded). If the model is unavailable or still invalid, a deterministic fallback
  summary is built from the same facts, so the user always receives a correct explanation.

  Results carry the run's sha256 and the fact-sheet version, so `explain`/`answer` can reuse a saved
  explanation for the same run (work/interpretations/) instead of spending another LLM call.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .config import ROOT, settings as load_settings
from .interpreter_prompts import interpreter_messages
from .llm import LLMClient, LLMError, LLMUnavailable, _Base
from .results_facts import (FACT_VERSION, FactSheet, Metric, build_facts, extract_numbers, load_run,
                            metric_keyword_problem, numbers_supported)
from .schemas import InterpretationResult, InterpreterClaim, InterpreterReply

WORK = ROOT / "work"
REFUSAL_PHRASES = ("do not show", "does not show", "not shown", "not available", "cannot determine",
                   "cannot tell", "no evidence", "not in the supplied", "insufficient", "not enough evidence")
UP_WORDS = ("increas", "rose", "rises", "higher", "grew", "grow", "more", "rais", "gain")
DOWN_WORDS = ("decreas", "fell", "fall", "lower", "reduc", "saving", "fewer", "less", "drop", "avoid")


class InterpreterInvalid(RuntimeError):
    """The LLM's explanation could not be validated after the bounded retries."""


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40] or "answer"


def _is_refusal(text: str) -> bool:
    lowered = (text or "").lower()
    return any(phrase in lowered for phrase in REFUSAL_PHRASES)


def _fmt_number(value: float) -> str:
    return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:g}"


def run_sha256(run: str | Path | dict, data: dict | None = None) -> str:
    """Stable fingerprint of a results file (or of a dict already loaded from one)."""
    if isinstance(run, (str, Path)):
        return hashlib.sha256(Path(run).read_bytes()).hexdigest()
    payload = data if data is not None else run
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _interpretation_path(root: Path, dataset: str, question: str) -> Path:
    folder = root / "interpretations" / _slug(dataset or "run")
    name = "explain" if not question else "answer_" + _slug(question)
    return folder / f"{name}.json"


def _direction_problem(text: str, metrics: list[Metric]) -> str | None:
    """A single signed change metric must not be described with the opposite direction."""
    if len(metrics) != 1:
        return None
    metric = metrics[0]
    if not (metric.name.endswith("_change") or metric.name == "fill_change_points"):
        return None
    lowered = (text or "").lower()
    up = any(word in lowered for word in UP_WORDS)
    down = any(word in lowered for word in DOWN_WORDS)
    value = metric.values[0] if metric.values else 0.0
    if value < 0 and up and not down:
        return f"metric {metric.name} is negative but the claim says it increased"
    if value > 0 and down and not up:
        return f"metric {metric.name} is positive but the claim says it decreased"
    return None


class Interpreter:
    def __init__(self, llm: _Base | None = None, work: Path | None = None, max_retries: int | None = None,
                 max_context_chars: int | None = None):
        self._llm = llm
        cfg = load_settings()
        self.max_retries = cfg.interpreter_max_retries if max_retries is None else max_retries
        self.max_context_chars = cfg.interpreter_max_context_chars if max_context_chars is None \
            else max_context_chars
        self.work = Path(work) if work is not None else WORK

    @property
    def llm(self) -> _Base:
        if self._llm is None:
            self._llm = LLMClient("interpreter")
        return self._llm

    def explain(self, run: str | Path | dict, scenario_dir: str | Path | None = None,
                use_cache: bool = True) -> InterpretationResult:
        """Explain the completed run in plain language, reusing a saved explanation for the same run."""
        data = load_run(run)
        digest = run_sha256(run, data)
        if use_cache:
            cached = self._load_cached(str(data.get("dataset") or ""), "", digest)
            if cached is not None:
                return cached
        sheet = build_facts(data, scenario_dir)
        result = self._run(sheet, question="", history=[])
        result.run_sha256, result.fact_version = digest, sheet.version
        return result

    def answer(self, question: str, run: str | Path | dict, scenario_dir: str | Path | None = None,
               history: list[dict] | None = None, use_cache: bool = True) -> InterpretationResult:
        """Answer a follow-up about the same run; the full evidence context is rebuilt every time."""
        question = question.strip()
        data = load_run(run)
        digest = run_sha256(run, data)
        if use_cache:
            cached = self._load_cached(str(data.get("dataset") or ""), question, digest)
            if cached is not None:
                return cached
        sheet = build_facts(data, scenario_dir)
        result = self._run(sheet, question=question, history=history or [])
        result.run_sha256, result.fact_version = digest, sheet.version
        return result

    def _load_cached(self, dataset: str, question: str, digest: str) -> InterpretationResult | None:
        path = _interpretation_path(self.work, dataset, question)
        if not path.exists():
            return None
        try:
            result = InterpretationResult.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if (result.fallback or result.run_sha256 != digest or result.fact_version != FACT_VERSION
                or result.status not in ("ok", "needs_modeler")):
            return None
        return result

    def _run(self, sheet: FactSheet, question: str, history: list[dict]) -> InterpretationResult:
        facts_text = sheet.render(self.max_context_chars)
        if sheet.notes:
            facts_text += "\n[note] " + " ".join(sheet.notes)
        messages = interpreter_messages(facts_text, sheet.template, sheet.model_changes, sheet.model_sources,
                                        question=question, history=history)
        try:
            reply = self._ask(messages, sheet)
        except LLMUnavailable as exc:
            return self._fallback("llm_unavailable", sheet, str(exc), question)
        except InterpreterInvalid as exc:
            return self._fallback("invalid", sheet, str(exc), question)
        return self._from_reply(reply, sheet, question, getattr(self._llm, "model", ""))

    def _ask(self, messages: list[dict], sheet: FactSheet) -> InterpreterReply:
        base = list(messages)
        tried: list[str] = []
        for attempt in range(self.max_retries + 1):
            try:
                reply = self.llm.chat_json(base, InterpreterReply, retries=0)
            except LLMUnavailable:
                raise
            except LLMError as exc:
                tried = [f"the interpreter's reply could not be read: {exc}"]
                if attempt < self.max_retries:
                    base = messages + [
                        {"role": "user", "content": "Your previous reply was not valid JSON. Reply again with "
                         "ONE JSON object that matches the requested format."}]
                    continue
                raise InterpreterInvalid("; ".join(tried))
            if reply.needs_modeler:
                return reply
            problems = self._validation_problems(reply, sheet)
            if not problems:
                return reply
            tried = problems
            if attempt < self.max_retries:
                base = messages + [
                    {"role": "assistant", "content": json.dumps(reply.model_dump())},
                    {"role": "user", "content": "Your reply could not be used:\n"
                     + "\n".join(f"- {problem}" for problem in problems)
                     + "\nReply again with ONE JSON object. Cite only the supplied fact ids, name the metric "
                       "for every number, and copy the metric values."}]
        raise InterpreterInvalid("the explanation failed validation: " + "; ".join(tried[:5]))

    @staticmethod
    def _validation_problems(reply: InterpreterReply, sheet: FactSheet) -> list[str]:
        problems: list[str] = []
        valid = sheet.refs()
        cited: set[str] = set()
        used_metrics: set[str] = set()
        for number, claim in enumerate(reply.claims, 1):
            refs = [str(ref).strip() for ref in claim.evidence_refs]
            bad = [ref for ref in refs if ref not in valid]
            if bad:
                problems.append(f"claim {number} cites unknown evidence: {', '.join(bad)}")
            refs = [ref for ref in refs if ref in valid]
            cited.update(refs)
            values = extract_numbers(claim.text)
            metric_names = [str(name).strip() for name in claim.metrics if str(name).strip()]
            known_metrics = sheet.metric_names(refs)
            unknown_metrics = [name for name in metric_names if name not in known_metrics]
            if unknown_metrics:
                problems.append(f"claim {number} cites unknown metric(s): {', '.join(unknown_metrics)}"
                                + (f" (cited facts show: {', '.join(sorted(known_metrics))})"
                                   if known_metrics else ""))
            if not refs and not _is_refusal(claim.text):
                problems.append(f"claim {number} must cite at least one evidence id")
            if values and not refs:
                problems.append(f"claim {number} contains numbers but cites no evidence")
            if values and not metric_names:
                problems.append(f"claim {number} contains numbers but names no metric")
            usable = [name for name in metric_names if name in known_metrics]
            if values and usable:
                allowed = sheet.metric_values(refs, usable)
                supported, bad_value = numbers_supported(values, allowed)
                if not supported:
                    problems.append(f"claim {number} states {_fmt_number(bad_value)}, which is not in metric(s) "
                                    f"{', '.join(usable)} of {', '.join(refs)}")
                selected = [metric for group in sheet.metrics_for(refs, usable).values()
                            for metric in group]
                for metric in selected:
                    keyword_problem = metric_keyword_problem(claim.text, metric)
                    if keyword_problem:
                        problems.append(f"claim {number}: {keyword_problem}")
                direction_problem = _direction_problem(claim.text, selected)
                if direction_problem:
                    problems.append(f"claim {number}: {direction_problem}")
            used_metrics.update(usable)
            unknown = sheet.unknown_ids(claim.text)
            if unknown:
                problems.append(f"claim {number} mentions unknown id(s): {', '.join(unknown)}")
        if reply.headline:
            values = extract_numbers(reply.headline)
            if values:
                allowed = (sheet.metric_values(cited, used_metrics) if used_metrics
                           else sheet.all_numbers())
                supported, bad_value = numbers_supported(values, allowed)
                if not supported:
                    problems.append(f"the headline states {_fmt_number(bad_value)}, which is not in the cited metrics")
            unknown = sheet.unknown_ids(reply.headline)
            if unknown:
                problems.append(f"the headline mentions unknown id(s): {', '.join(unknown)}")
        for number, caveat in enumerate(reply.caveats, 1):
            values = extract_numbers(caveat)
            if values:
                supported, bad_value = numbers_supported(values, sheet.all_numbers())
                if not supported:
                    problems.append(f"caveat {number} states {_fmt_number(bad_value)}, which is not in the supplied facts")
        if not reply.claims and not reply.needs_modeler:
            problems.append("the reply has no claims")
        return problems

    @staticmethod
    def _from_reply(reply: InterpreterReply, sheet: FactSheet, question: str,
                    model: str = "") -> InterpretationResult:
        if reply.needs_modeler:
            return InterpretationResult(
                status="needs_modeler", dataset=sheet.dataset, question=question, headline=reply.headline,
                caveats=reply.caveats, follow_up_questions=reply.follow_up_questions,
                model=model, message=reply.needs_modeler)
        by_id = sheet.by_id()
        citations: list[str] = []
        for claim in reply.claims:
            for ref in claim.evidence_refs:
                if ref in by_id and ref not in citations:
                    citations.append(ref)
        return InterpretationResult(
            status="ok", dataset=sheet.dataset, question=question, headline=reply.headline,
            claims=reply.claims, caveats=reply.caveats, follow_up_questions=reply.follow_up_questions,
            citations=citations, evidence={ref: by_id[ref].text for ref in citations}, model=model)

    def _fallback(self, status: str, sheet: FactSheet, reason: str,
                  question: str = "") -> InterpretationResult:
        by_id = sheet.by_id()
        preferred = [fact_id for fact_id in ("C1", "R1", "S2", "S4", "K1", "U1") if fact_id in by_id]
        if not preferred:
            preferred = [fact.id for fact in sheet.facts[:4]]
        claims = [InterpreterClaim(text=by_id[fact_id].text, evidence_refs=[fact_id])
                  for fact_id in preferred]
        name = sheet.template.get("disruption_name") or sheet.dataset or "this run"
        headline = f"Results for {name}."
        why = ("the interpreter model was unavailable" if status == "llm_unavailable"
               else "the interpreter's reply could not be grounded in the run evidence")
        return InterpretationResult(
            status=status, dataset=sheet.dataset, question=question, headline=headline, claims=claims,
            caveats=[f"This summary was built deterministically from sim_results.json because {why}."],
            citations=preferred, evidence={fact_id: by_id[fact_id].text for fact_id in preferred},
            model=getattr(self._llm, "model", ""), message=reason, fallback=True)


def save_interpretation(result: InterpretationResult, run: str | Path | dict,
                        work: str | Path | None = None) -> Path:
    """Write the explanation under work/interpretations/<dataset>/, never into a scenario folder."""
    root = Path(work) if work is not None else WORK
    dataset = result.dataset or (Path(run).parent.name if isinstance(run, (str, Path)) else "run")
    path = _interpretation_path(root, dataset, result.question)
    result.saved_path = str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path
