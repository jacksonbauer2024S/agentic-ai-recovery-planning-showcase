"""Command line for the modeler (run from the repository root).

  python -m agents.cli ping
        checks the .env key, lists VT ARC's live models, shows which model each role gets, sends one test prompt
  python -m agents.cli parse --dataset datasets/small "Our supplier in Taiwan lost half its capacity in weeks 4-9"
        steps 2-5: asks clarifying questions in the terminal, shows the approval text, saves the confirmed
        template to work/templates/<name>.json   (--yes approves without asking, for scripted runs)
  python -m agents.cli draft --dataset datasets/small --template work/templates/<name>.json
        steps 6-7: drafts the model edits, runs the twin's check, prints status + diff; the result is saved as
        work/drafts/<dataset>/<name>/round_1.result.json
  python -m agents.cli model --dataset datasets/small "..." [--review]
        parse + confirm + draft in one go; --review adds the bounded skeptic loop
  python -m agents.cli review --result work/drafts/<dataset>/<name>/round_1.result.json
        reviews one saved draft and writes round_1.skeptic.json next to it
  python -m agents.cli interpret --run outputs/<dataset>/<scenario>/sim_results.json [--scenario DIR] [--json]
        read-only explanation of a finished run, with every number cited to a named deterministic metric
  python -m agents.cli ask --run outputs/<dataset>/<scenario>/sim_results.json "question" [--scenario DIR] [--json]
        follow-up question about the same run; what-if requests are sent back to the modeler
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .config import ROOT, settings
from .interpreter import Interpreter, save_interpretation
from .llm import LLMClient, LLMUnavailable
from .modeler import Modeler, save_result, slug
from .review import review_and_revise, save_review
from .schemas import ModelerResult, ReviewResult
from .skeptic import Skeptic


def _ping() -> int:
    cfg = settings()
    print(f"endpoint : {cfg.base_url}")
    print(f"api key  : {'set (' + cfg.api_key[:5] + '...)' if cfg.api_key else 'MISSING - add VT_ARC_API_KEY to .env'}")
    if not cfg.api_key:
        return 1
    try:
        m = LLMClient("modeler", cfg)
        print(f"live     : {', '.join(m.live_models())}")
        s = LLMClient("skeptic", cfg, avoid_model=m.model)
        print(f"modeler  -> {m.model}\nskeptic  -> {s.model}")
        t0 = time.time()
        out = m.chat([{"role": "user", "content": 'Reply with exactly: {"ok": true}'}], max_tokens=200)
        print(f"test call: {out.strip()[:80]!r} in {time.time() - t0:.1f} s")
        return 0
    except LLMUnavailable as e:
        print(f"NOT REACHABLE: {e}")
        return 2


def _confirm_loop(mod: Modeler, report: str, dataset: str, yes: bool, max_rounds: int = 4) -> dict | None:
    answers: list[str] = []
    prev = None
    for _ in range(max_rounds):
        res = mod.parse(report, dataset, answers=answers, previous_template=prev)
        prev = res.template
        for f in res.findings:
            print(f"  [check] {f}")
        if res.status == "needs_clarification":
            print("\nThe modeler needs more information:")
            for q in res.questions:
                print(f"  - {q}")
            if yes or not sys.stdin.isatty():
                print("(not interactive: stopping here)")
                return None
            answers.append(input("\nYour answer: ").strip())
            continue
        print("\nPlease confirm the disruption:\n  " + res.confirmation_text)
        print("\ntemplate.json:\n" + json.dumps(res.template, indent=2))
        if yes:
            return res.template
        a = input("\nApprove? [y = yes / anything else = your correction]: ").strip()
        if a.lower() in ("y", "yes"):
            return res.template
        answers.append(a)
    print("No confirmed template after the round limit.")
    return None


def _print_result(res) -> None:
    print(f"\nstatus : {res.status}\nmodel  : {res.model}\n{res.message}")
    for a in res.attempts:
        errs = a.guard_errors + a.check_errors
        print(f"  attempt {a.number}: {'ok' if a.ok else f'{len(errs)} problem(s)'}"
              + "".join(f"\n      - {e[:200]}" for e in errs[:6]))
    rep = res.check_report or {}
    ch = rep.get("changes") or {}
    for side in ("planner_parameters", "world_parameters", "belief_vs_truth"):
        if ch.get(side):
            print(f"\n{side}:\n  " + "\n  ".join(ch[side][:15]))
    if rep.get("warnings"):
        print("\nwarnings:\n  " + "\n  ".join(rep["warnings"]))
    if res.findings:
        print("\nguard findings (for the skeptic):\n  " + "\n  ".join(res.findings[:15]))
    if rep.get("test_run"):
        print("\ntest run (1 simulation):")
        for k, v in rep["test_run"].items():
            if isinstance(v, dict):
                print(f"  {k:<11} fill {v['fill_rate']:.1%}  lost {v['lost_units']:,.1f}  cost {v['overall_cost']:,.0f}")
    if res.diff:
        print("\ndiff:\n" + res.diff)
    print(f"\ndraft folder: {res.draft_folder}\nresult      : {save_result(res)}")


def _print_review(review) -> None:
    print(f"\nreview : {review.status}\n{review.message}")
    if review.skeptic:
        print(f"skeptic: {review.skeptic.model or '(no model call)'}  rounds: {review.skeptic.rounds}")
        v = review.skeptic.verdict
        if v:
            for o in v.objections:
                print(f"  [{o.severity}/{o.category}] {o.message}")
                if o.evidence_refs:
                    print(f"      evidence: {', '.join(o.evidence_refs)}")
                if o.suggested_fix:
                    print(f"      fix: {o.suggested_fix}")
            for j in v.warning_judgments:
                print(f"  warning {j.id}: {j.judgment} ({j.reason})")
        if review.skeptic.reviewed_files:
            print("  reviewed files:")
            for name, h in review.skeptic.reviewed_files.items():
                print(f"    {name:<18} {h[:16]}")
    print(f"rounds : {len(review.history)}")
    _print_result(review.result)


def _print_interpretation(res) -> None:
    print(f"\nstatus : {res.status}" + ("  (deterministic fallback)" if res.fallback else ""))
    print(f"model  : {res.model or '(no model call)'}")
    if res.question:
        print(f"question: {res.question}")
    if res.headline:
        print(f"\n{res.headline}")
    for claim in res.claims:
        refs = ", ".join(claim.evidence_refs) or "no citation"
        print(f"- {claim.text}\n    evidence: {refs}")
    if res.caveats:
        print("\ncaveats:\n  " + "\n  ".join(res.caveats))
    if res.follow_up_questions:
        print("\nfollow-up questions:\n  " + "\n  ".join(res.follow_up_questions))
    if res.evidence:
        print("\nevidence used:")
        for ref, text in res.evidence.items():
            print(f"  [{ref}] {text}")
    if res.message and res.status != "ok":
        print(f"\nmessage: {res.message}")


def main() -> None:
    p = argparse.ArgumentParser(prog="agents")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ping")
    for name in ("parse", "model"):
        q = sub.add_parser(name)
        q.add_argument("--dataset", required=True)
        q.add_argument("report")
        q.add_argument("--yes", action="store_true")
        if name == "model":
            q.add_argument("--review", action="store_true", help="add the bounded skeptic review loop")
            q.add_argument("--max-rounds", type=int, default=None)
    d = sub.add_parser("draft")
    d.add_argument("--dataset", required=True)
    d.add_argument("--template", required=True)
    r = sub.add_parser("review")
    r.add_argument("--result", required=True, help="a saved round_N.result.json")
    i = sub.add_parser("interpret")
    i.add_argument("--run", required=True, help="a sim_results.json file")
    i.add_argument("--scenario", default=None, help="the scenario folder, for the base/modified model text")
    i.add_argument("--json", action="store_true", help="print the full result as JSON")
    q = sub.add_parser("ask")
    q.add_argument("--run", required=True, help="a sim_results.json file")
    q.add_argument("question")
    q.add_argument("--scenario", default=None, help="the scenario folder, for the base/modified model text")
    q.add_argument("--json", action="store_true", help="print the full result as JSON")
    a = p.parse_args()

    if a.cmd == "ping":
        sys.exit(_ping())
    if a.cmd == "review":
        res = ModelerResult.model_validate_json(Path(a.result).read_text())
        verdict = Skeptic().review(res)
        out = Path(a.result).with_suffix(".skeptic.json")
        out.write_text(verdict.model_dump_json(indent=2) + "\n")
        _print_review(ReviewResult(status=verdict.status, result=res, skeptic=verdict,
                                   message=verdict.message))
        print(f"\nskeptic result: {out}")
        sys.exit(0 if verdict.status == "approved" else 1)
    if a.cmd in ("interpret", "ask"):
        interp = Interpreter()
        try:
            res = (interp.explain(a.run, a.scenario) if a.cmd == "interpret"
                   else interp.answer(a.question, a.run, a.scenario))
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as e:
            print(f"cannot read the run file: {e}", file=sys.stderr)
            sys.exit(2)
        path = save_interpretation(res, a.run, interp.work)
        if a.json:
            print(res.model_dump_json(indent=2))
        else:
            _print_interpretation(res)
            print(f"\ninterpretation saved: {path}")
        sys.exit(0 if res.status in ("ok", "needs_modeler") else 1)
    mod = Modeler()
    if a.cmd == "draft":
        res = mod.draft(json.loads(Path(a.template).read_text()), a.dataset)
        _print_result(res)
        sys.exit(0 if res.status == "ready_for_review" else 1)
    tpl = _confirm_loop(mod, a.report, a.dataset, a.yes)
    if tpl is None:
        sys.exit(1)
    out = ROOT / "work" / "templates" / f"{slug(tpl['disruption_name'] or 'disruption')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(tpl, indent=2) + "\n")
    print(f"\nconfirmed template saved: {out}")
    if a.cmd == "model":
        if a.review:
            review = review_and_revise(mod, Skeptic(), tpl, a.dataset, a.max_rounds)
            print(f"\nreview result: {save_review(review)}")
            _print_review(review)
            sys.exit(0 if review.status == "approved" else 1)
        res = mod.draft(tpl, a.dataset)
        _print_result(res)
        sys.exit(0 if res.status == "ready_for_review" else 1)


if __name__ == "__main__":
    main()
