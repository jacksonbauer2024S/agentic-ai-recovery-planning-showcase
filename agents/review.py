"""Deterministic modeler/skeptic review loop (no graph framework needed).

HOW TO READ THIS FILE
  `review_and_revise()` is the loop the orchestrator (or the UI until the orchestrator exists) calls:
      modeler draft -> deterministic check -> skeptic review
      approved? -> done
      rejected? -> modeler.revise(objections) -> repeat, up to SKEPTIC_MAX_ROUNDS
      round limit -> return the last result with every open objection

  Every transition is plain code. The LLM only decides two structured things: the draft and the verdict.
  `save_review()` writes the audit trail next to the draft folders, never inside a scenario folder.
"""
from __future__ import annotations

from pathlib import Path

from .modeler import save_result
from .schemas import ModelerResult, ReviewResult, ReviewStep, SkepticResult


def review_and_revise(modeler, skeptic, template: dict, dataset: str | Path,
                      max_rounds: int | None = None) -> ReviewResult:
    """Run the bounded draft/review loop. Never simulates and never edits a scenario by itself."""
    rounds = max_rounds or skeptic.max_rounds
    result: ModelerResult = modeler.draft(template, dataset)
    history: list[ReviewStep] = []
    last_skeptic: SkepticResult | None = None

    for round_no in range(1, rounds + 1):
        if result.status != "ready_for_review":
            return ReviewResult(status=result.status, result=result, skeptic=last_skeptic, history=history,
                                message=result.message)
        verdict = skeptic.review(result, round_no=round_no)
        last_skeptic = verdict
        history.append(ReviewStep(round=round_no, result=result, skeptic=verdict))
        if verdict.status == "approved":
            return ReviewResult(status="approved", result=result, skeptic=verdict, history=history,
                                message=verdict.message)
        if verdict.status != "rejected":
            status = "llm_unavailable" if verdict.status == "llm_unavailable" else "invalid"
            return ReviewResult(status=status, result=result, skeptic=verdict, history=history,
                                message=verdict.message)
        if round_no >= rounds:
            break
        objections = verdict.blocking()
        if not objections:
            objections = [verdict.message]
        result = modeler.revise(result, objections)

    return ReviewResult(
        status="rejected", result=result, skeptic=last_skeptic, history=history,
        message=(f"Round limit reached after {rounds} round(s). Open objections: "
                 + "; ".join((last_skeptic.blocking() if last_skeptic else [])[:8])))


def save_review(review: ReviewResult) -> Path:
    """Persist the loop result and each round's modeler/skeptic result outside the scenario folders."""
    for step in review.history:
        save_result(step.result)
        out = Path(step.result.draft_folder).with_suffix(".skeptic.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(step.skeptic.model_dump_json(indent=2) + "\n")
    out = Path(review.result.draft_folder).with_suffix(".review.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(review.model_dump_json(indent=2) + "\n")
    return out
