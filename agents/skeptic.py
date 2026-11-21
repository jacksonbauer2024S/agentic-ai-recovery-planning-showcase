"""The SKEPTIC agent: read-only VALIDATOR of a modeler draft before it may be simulated.

HOW TO READ THIS FILE
  `Skeptic.review(result)` is the entry point. It:
    1. refuses to review anything that did not pass the deterministic check,
    2. builds a fresh evidence packet (template, base files, edited files, diff, check facts, warnings),
    3. asks an LLM for a structured `SkepticVerdict`,
    4. validates every evidence reference and every warning judgment in code,
    5. forces a rejection when a blocking objection is present, even if the LLM said approve,
    6. treats advisory-only observations as non-blocking, because the modeler and check own the mathematics.

  The skeptic validates fidelity and authorization, not modeling quality. It never imports or executes the
  model files, never writes into the scenario folder, and never sees the modeler's notes or reasoning. The
  caller persists `SkepticResult` next to the modeler result.

  `Skeptic(llm=...)` lets tests use FakeLLM. Without an injected client it uses the "skeptic" role and asks
  for a model different from the one that produced the draft (LLM diversity).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .config import ROOT, settings as load_settings
from .llm import LLMClient, LLMError, LLMUnavailable, _Base
from .prompts import skeptic_messages
from .schemas import ModelerResult, SkepticResult, SkepticVerdict

BASE_ENGINE = ROOT / "twin" / "optimization_engine.py"
BASE_WORLD = ROOT / "twin" / "world.py"


def _read(path: Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def _hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _numbered(lines: list[str], prefix: str) -> list[dict]:
    return [{"id": f"{prefix}{i}", "text": str(line)} for i, line in enumerate(lines, 1)]


def build_review_packet(result: ModelerResult) -> dict:
    """Everything the skeptic may see, with stable evidence ids. Modeler notes are never part of this dict."""
    rep = result.check_report or {}
    folder = Path(result.draft_folder)
    files = {
        "BASE_ENGINE": (BASE_ENGINE, _read(BASE_ENGINE)),
        "SCENARIO_ENGINE": (folder / "optimization_engine.py", _read(folder / "optimization_engine.py")),
        "BASE_WORLD": (BASE_WORLD, _read(BASE_WORLD)),
        "SCENARIO_WORLD": (folder / "world.py", _read(folder / "world.py")),
    }
    warnings = _numbered(list(rep.get("warnings") or []), "W")
    guard = _numbered(list(result.findings or []), "G")
    diff = _numbered([line for line in (result.diff or "").splitlines() if line.strip()], "D")

    changes: list[str] = []
    ch = rep.get("changes") or {}
    for side in ("planner_parameters", "world_parameters", "belief_vs_truth"):
        changes += [f"{side}: {line}" for line in (ch.get(side) or [])]
    for file, names in (ch.get("changed_functions") or {}).items():
        changes += [f"changed_functions[{file}]: {line}" for line in (names or [])]
    change_rows = _numbered(changes, "C")

    valid_refs = {"T1", "CHECK", "R1", "F:BASE_ENGINE", "F:SCENARIO_ENGINE", "F:BASE_WORLD", "F:SCENARIO_WORLD"}
    valid_refs |= {r["id"] for r in warnings + guard + diff + change_rows}
    return {
        "template": result.template,
        "dataset": result.dataset,
        "check_ok": bool(rep.get("ok")),
        "check_errors": list(rep.get("errors") or []),
        "warnings": warnings,
        "changes": change_rows,
        "guard": guard,
        "diff": diff,
        "test_run": rep.get("test_run"),
        "files": {k: v[1] for k, v in files.items()},
        "file_hashes": {k: _hash(v[0]) for k, v in files.items()},
        "valid_refs": valid_refs,
    }


class Skeptic:
    def __init__(self, llm: _Base | None = None, max_rounds: int | None = None):
        self._llm = llm
        cfg = load_settings()
        self.max_rounds = max_rounds or cfg.skeptic_max_rounds
        self.parse_retries = cfg.parse_max_retries

    def _client(self, avoid_model: str | None) -> _Base:
        if self._llm is None:
            self._llm = LLMClient("skeptic", avoid_model=avoid_model or None)
        return self._llm

    def review(self, result: ModelerResult, round_no: int = 1) -> SkepticResult:
        """Review one draft. A failed deterministic check is rejected without spending an LLM call."""
        rep = result.check_report or {}
        if result.status != "ready_for_review" or not rep.get("ok"):
            why = "; ".join((rep.get("errors") or [])[:5]) or f"status is {result.status}"
            return SkepticResult(status="rejected", model="",
                                 message=f"Not reviewable: the deterministic check did not pass ({why})",
                                 rounds=round_no)
        try:
            packet = build_review_packet(result)
        except Exception as e:
            return SkepticResult(status="rejected", message=f"Not reviewable: {type(e).__name__}: {e}",
                                 rounds=round_no)

        messages = skeptic_messages(packet)
        tried = []
        for attempt in range(self.parse_retries + 1):
            try:
                verdict = self._client(result.model).chat_json(messages, SkepticVerdict, retries=0)
            except LLMUnavailable as e:
                return SkepticResult(status="llm_unavailable", model=getattr(self._llm, "model", ""),
                                     message=str(e), reviewed_files=packet["file_hashes"], rounds=round_no)
            except LLMError as e:
                tried = [f"the skeptic's reply could not be read: {e}"]
                if attempt < self.parse_retries:
                    messages = messages + [
                        {"role": "user", "content": f"Your reply was unusable: {e}. Reply again with ONE JSON "
                         "object that matches the requested format."}]
                    continue
                return SkepticResult(status="invalid", model=getattr(self._llm, "model", ""),
                                     message=tried[0], reviewed_files=packet["file_hashes"], rounds=round_no)
            problems = self._validation_problems(verdict, packet)
            if not problems:
                return self._result(verdict, packet, round_no, getattr(self._llm, "model", ""))
            tried = problems
            if attempt < self.parse_retries:
                messages = messages + [
                    {"role": "assistant", "content": verdict.model_dump_json()},
                    {"role": "user", "content": "Your verdict could not be used:\n"
                     + "\n".join(f"- {p}" for p in problems)
                     + "\nReply again with ONE JSON object and cite only the supplied evidence ids."}]
        return SkepticResult(status="invalid", model=getattr(self._llm, "model", ""),
                             message="the skeptic's verdict failed validation: " + "; ".join(tried[:5]),
                             reviewed_files=packet["file_hashes"], rounds=round_no)

    @staticmethod
    def _validation_problems(verdict: SkepticVerdict, packet: dict) -> list[str]:
        valid = packet["valid_refs"]
        problems = []
        for i, obj in enumerate(verdict.objections, 1):
            bad = [r for r in obj.evidence_refs if r not in valid]
            if bad:
                problems.append(f"objection {i} cites unknown evidence: {', '.join(bad)}")
            if obj.severity == "blocking" and not obj.evidence_refs:
                problems.append(f"blocking objection {i} has no evidence_refs")
        warned = {w["id"] for w in packet["warnings"]}
        judged = [j.id for j in verdict.warning_judgments]
        missing = sorted(warned - set(judged))
        extra = sorted(set(judged) - warned)
        if missing:
            problems.append("every check warning must be judged; missing: " + ", ".join(missing))
        if extra:
            problems.append("warning judgments cite ids that were not supplied: " + ", ".join(extra))
        return problems

    @staticmethod
    def _result(verdict: SkepticVerdict, packet: dict, round_no: int, model: str) -> SkepticResult:
        blocking = [o for o in verdict.objections if o.severity == "blocking"]
        bad_warning = [j for j in verdict.warning_judgments if j.judgment in ("unintended", "unclear")]
        if (blocking or bad_warning) and verdict.verdict == "approve":
            verdict.verdict = "reject"
            verdict.summary = ("Code forced a reject because "
                               + ("a blocking objection was present" if blocking else
                                  "a check warning was judged unintended or unclear")
                               + ". " + verdict.summary)
        elif verdict.verdict == "reject" and not blocking and not bad_warning:
            verdict.verdict = "approve"
            verdict.summary = ("Code treated this as an approval because only advisory observations were "
                               "supplied. " + verdict.summary)
        status = "approved" if verdict.verdict == "approve" else "rejected"
        if status == "approved":
            message = "Skeptic approved the draft. " + verdict.summary
        else:
            why = [o.message for o in blocking] + [j.reason or j.judgment for j in bad_warning]
            message = "Skeptic rejected the draft. " + verdict.summary
            if why:
                message += " Blocking: " + "; ".join(why[:5])
        return SkepticResult(status=status, verdict=verdict, model=model, message=message,
                             reviewed_files=packet["file_hashes"], rounds=round_no)
