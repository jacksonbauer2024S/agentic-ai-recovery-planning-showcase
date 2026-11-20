"""Command line for the modeler (run from the repository root).

  python -m agents.cli ping
        checks the .env key, lists VT ARC's live models, shows which model each role gets, sends one test prompt
  python -m agents.cli parse --dataset datasets/small "Our supplier in Taiwan lost half its capacity in weeks 4-9"
        steps 2-5: asks clarifying questions in the terminal, shows the approval text, saves the confirmed
        template to work/templates/<name>.json   (--yes approves without asking, for scripted runs)
  python -m agents.cli draft --dataset datasets/small --template work/templates/<name>.json
        steps 6-7: drafts the model edits, runs the twin's check, prints status + diff; the result is saved as
        work/drafts/<dataset>/<name>/round_1.result.json
  python -m agents.cli model --dataset datasets/small "..."
        parse + confirm + draft in one go (the modeler's part of the pipeline, without skeptic and orchestrator)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .config import ROOT, settings
from .llm import LLMClient, LLMUnavailable
from .modeler import Modeler, save_result, slug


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


def main() -> None:
    p = argparse.ArgumentParser(prog="agents")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ping")
    for name in ("parse", "model"):
        q = sub.add_parser(name)
        q.add_argument("--dataset", required=True)
        q.add_argument("report")
        q.add_argument("--yes", action="store_true")
    d = sub.add_parser("draft")
    d.add_argument("--dataset", required=True)
    d.add_argument("--template", required=True)
    a = p.parse_args()

    if a.cmd == "ping":
        sys.exit(_ping())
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
        res = mod.draft(tpl, a.dataset)
        _print_result(res)
        sys.exit(0 if res.status == "ready_for_review" else 1)


if __name__ == "__main__":
    main()
