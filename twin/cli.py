"""Command line of the twin (the orchestrator calls the same three commands).

  python -m twin.cli new   --dataset datasets/small --name taiwan_strike
        creates scenarios/<dataset>/<name>/ with copies of the base model files and a template to fill in
  python -m twin.cli check --dataset datasets/small --scenario scenarios/small/taiwan_capacity_loss
        deterministic checks of the edited files (twin/check.py); prints and saves check_report.json
  python -m twin.cli run   --dataset datasets/small --scenario scenarios/small/taiwan_capacity_loss
        nominal / do nothing / recovery; saves sim_results.json and twin_results.png

HOW TO READ THIS FILE
  `main()` reads the options and calls models / check / scenarios, which do all the work. Outputs go to
  outputs/<dataset>/<scenario>/ unless --out is given. Exit code 1 means the check failed.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

from . import models

TEMPLATE = {
    "disruption_name": "",
    "description": "",          # the description confirmed with the user, in plain words
    "start_period": None,       # first disrupted period (periods are numbered from 0)
    "end_period": None,         # last disrupted period
    "known_from_period": None,  # optional: when the planner learns of it (default: start_period)
}


def _out(a, name: str) -> Path:
    return Path(a.out) if a.out else Path("outputs") / Path(a.dataset).name / Path(a.scenario).name / name


def main() -> None:
    p = argparse.ArgumentParser(prog="twin")
    sub = p.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("new", help="create a scenario folder from the base model files")
    n.add_argument("--dataset", required=True)
    n.add_argument("--name", required=True)
    n.add_argument("--root", default="scenarios")
    c = sub.add_parser("check", help="check a scenario folder")
    r = sub.add_parser("run", help="run nominal / do-nothing / recovery for a scenario")
    for q in (c, r):
        q.add_argument("--dataset", required=True)                   # a folder in datasets/
        q.add_argument("--scenario", required=True)                  # a scenario folder
        q.add_argument("--out", default=None)
    c.add_argument("--no-test-run", action="store_true")
    r.add_argument("--runs", type=int, default=None)                 # default: params.json
    r.add_argument("--seed", type=int, default=None)                 # default: params.json
    r.add_argument("--workers", type=int, default=None, help="parallel processes (default: CPUs - 1)")
    r.add_argument("--no-figure", action="store_true")
    a = p.parse_args()

    if a.cmd == "new":
        folder = Path(a.root) / Path(a.dataset).name / a.name
        if folder.exists():
            sys.exit(f"{folder} already exists")
        folder.mkdir(parents=True)
        shutil.copy(models.BASE_ENGINE, folder / "optimization_engine.py")
        shutil.copy(models.BASE_WORLD, folder / "world.py")
        (folder / "template.json").write_text(json.dumps({**TEMPLATE, "disruption_name": a.name}, indent=2) + "\n")
        print(f"created {folder}: edit template.json, optimization_engine.py, world.py; then run check")
        return

    if a.cmd == "check":
        from .check import check
        rep = check(a.dataset, a.scenario, test_run=not a.no_test_run)
        out = _out(a, "check_report.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, indent=2, default=str) + "\n")
        print(json.dumps(rep, indent=2, default=str))
        print(f"-> {out}")
        sys.exit(0 if rep["ok"] else 1)

    # ---- run the three scenarios
    from .scenarios import run
    t0 = time.time()
    res = run(a.dataset, a.scenario, a.runs, a.seed, a.workers)
    runtime = round(time.time() - t0, 1)   # printed only, so sim_results.json stays byte-identical across runs
    out = _out(a, "sim_results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    if not a.no_figure:
        from .viz import draw          # imported here so matplotlib is only loaded when a figure is wanted
        draw(res, out.with_name("twin_results.png"))
    sc = res["scenarios"]
    print(f"{res['disruption_name']} on {res['dataset']} ({sc['nominal']['runs']} runs, {runtime} s)")
    print(f"{'scenario':<12}{'cost':>14}{'lost units':>13}{'fill':>8}")
    for k, s in sc.items():
        print(f"{k:<12}{s['overall_cost_mean']:>14,.0f}{s['lost_demand_units_mean']:>13,.1f}{s['fill_rate_mean']:>8.1%}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
