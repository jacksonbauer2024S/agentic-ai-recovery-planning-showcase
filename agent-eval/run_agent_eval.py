"""Test the agentic system on the disruptions-data entries without showing it the ground-truth models.

HOW TO READ THIS FILE
  For each selected entry:
    1. AGENT   the modeler + skeptic review loop (agents.review.review_and_revise) gets ONLY the entry's confirmed
               template (template.json fields: name, description, window, details). No parse step, no questions
               answered. The agents see what their prompts contain (template, dataset summary, base functions,
               AGENT_GUIDE.md); nothing from disruptions-data/ is put in a prompt. Its work folder is
               agent-eval/<instance>/<entry>/work/, and the final draft is copied to agent_model/.
    2. MODEL   the agent's change list (twin.check.parameter_changes) is compared line by line with the entry's
               hidden expected_changes.
    3. SCORE   10 seeds (disruption_types.yaml), common random numbers, always in the HIDDEN TRUE WORLD
               (the entry's world.py and data/). Modes:
                 baseline     nominal world, base planner                   (stored in the entry)
                 do_nothing   true world, baseline orders replayed          (stored in the entry)
                 oracle       true world, ground-truth planner from start   (stored in the entry; reference only)
                 agent        true world, AGENT's planner from start + AGENT_DELAY  (the agent answers within a day)
                 human        true world, AGENT's planner from start + HUMAN_DELAY  (an analyst team needs 5 days
                                                                                   to build the same plan)
  The ground truth is read only by this script (steps 2 and 3), never by the agents.

  .venv/bin/python agent-eval/run_agent_eval.py 0001 0007 0014          (from digital_twin/)
  .venv/bin/python agent-eval/run_agent_eval.py 0001 --skip-agent       (re-score an existing agent run)
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent                 # agent-eval/
TWIN_ROOT = HERE.parent                                # digital_twin/
sys.path.insert(0, str(TWIN_ROOT))
sys.path.insert(0, str(TWIN_ROOT / "disruptions-data"))

import numpy as np                                     # noqa: E402

INSTANCE = "medium-supplygraph"
DATASET = TWIN_ROOT / "datasets" / INSTANCE
GT_ROOT = TWIN_ROOT / "disruptions-data" / INSTANCE
OUT = HERE / INSTANCE
AGENT_DELAY = 1          # periods (= days in SupplyGraph) from the disruption start until the agent's plan is used
HUMAN_DELAY = 5          # same plan, used 5 days after the start
# Before its plan is ready, a team facing a management rule (class 9) places NO orders: ordering on the old plan
# would break the rule, so it stops and loses demand instead. Other classes keep the old plan until then (the
# true world refuses what cannot be delivered, and no rule is broken).
STOP_WITHOUT_PLAN_CLASSES = ("9.",)
WORKERS = 31
AGENT_PROCESSES = 6      # agent pipelines run at the same time (LLM endpoint load)
VIOLATION_TOL = 1e-3     # LP round-off: smaller excesses are not counted


# ---------------------------------------------------------------------------------------------------------
# Rule violations (class 9). A management rule changes only the planner: the true world does not enforce it,
# so a planner that does not know the rule yet breaks it without any cost. These checks read the orders a run
# PLACED (before supplier confirmation) and measure how far they exceed the rule, per the entry's
# expected_constraints. requested = {period: {(s, p, w): units}}.
# ---------------------------------------------------------------------------------------------------------
def _rule_0011(requested, net):
    """PL2103 <= 1000 units per period, periods 14-41."""
    per = {k: max(0.0, sum(q for (s, p, w), q in o.items() if s == "PL2103") - 1000) for k, o in requested.items()
           if 14 <= k <= 41}
    return per, "units"


def _rule_0012(requested, net):
    """From period 7: units of p from plant s <= 0.5 x units of p from all plants, per period."""
    per = {}
    for k, o in requested.items():
        if k < 7:
            continue
        tot, by = {}, {}
        for (s, p, w), q in o.items():
            tot[p] = tot.get(p, 0.0) + q
            by[(s, p)] = by.get((s, p), 0.0) + q
        per[k] = sum(max(0.0, q - 0.5 * tot[p]) for (s, p), q in by.items())
    return per, "units"


def _rule_0013(requested, net):
    """Periods 21-41: sum of (unit price + transport cost) x units ordered <= 85000."""
    from twin import models
    E = models.load(models.BASE_ENGINE)
    per = {}
    for k, o in requested.items():
        if 21 <= k <= 41:
            spend = sum((E.unit_price(net, s, p, k) + E.transport_cost(net, s, w, k)) * q for (s, p, w), q in o.items())
            per[k] = max(0.0, spend - 85000)
    return per, "money"


RULES = {"0011": _rule_0011, "0012": _rule_0012, "0013": _rule_0013}


def violations(num: str, requested: dict, net) -> dict | None:
    if num not in RULES:
        return None
    per, unit = RULES[num](requested, net)
    bad = {k: v for k, v in per.items() if v > VIOLATION_TOL}
    return {"excess": round(sum(bad.values()), 4), "unit": unit, "periods_violated": sorted(bad)}


def stops_without_plan(gt: Path) -> bool:
    classes = json.loads((gt / "entry.json").read_text())["classes"]
    return any(c.startswith(STOP_WITHOUT_PLAN_CLASSES) for c in classes)


def entry_folder(num: str) -> Path:
    hits = sorted(GT_ROOT.glob(f"{INSTANCE}-{num}_*"))
    if len(hits) != 1:
        raise SystemExit(f"entry {num}: expected one folder, found {len(hits)}")
    return hits[0]


# ---------------------------------------------------------------------------------------------------------
# 1. Agent (one process per entry: the check runs a test simulation and loads model modules)
# ---------------------------------------------------------------------------------------------------------
def task_agent(num: str) -> dict:
    from agents.modeler import Modeler
    from agents.review import review_and_revise, save_review
    from agents.skeptic import Skeptic

    gt = entry_folder(num)
    out = OUT / gt.name
    work = out / "work"
    if work.exists():
        shutil.rmtree(work)
    template = json.loads((gt / "entry.json").read_text())["template"]   # the only ground-truth input
    t0 = time.time()
    modeler, skeptic = Modeler(work=work), Skeptic()
    review = review_and_revise(modeler, skeptic, template, DATASET)
    seconds = time.time() - t0
    save_review(review)

    final = Path(review.result.draft_folder)
    model_dir = out / "agent_model"
    if model_dir.exists():
        shutil.rmtree(model_dir)
    has_model = final.exists() and (final / "optimization_engine.py").exists()
    if has_model:
        shutil.copytree(final, model_dir, ignore=shutil.ignore_patterns("__pycache__"))
    rounds = []
    for step in review.history:
        v = step.skeptic.verdict
        rounds.append({
            "round": step.round, "modeler_status": step.result.status, "modeler_model": step.result.model,
            "modeler_attempts": len(step.result.attempts), "skeptic_status": step.skeptic.status,
            "skeptic_model": step.skeptic.model,
            "blocking_objections": [o.message for o in v.objections if o.severity == "blocking"] if v else [],
            "advisory_objections": [o.message for o in v.objections if o.severity == "advisory"] if v else [],
        })
    return {"entry": gt.name, "status": review.status, "message": review.message, "seconds": round(seconds, 1),
            "rounds": rounds, "final_modeler_status": review.result.status,
            "final_attempts": [{"number": a.number, "ok": a.ok, "problems": (a.guard_errors + a.check_errors)[:8]}
                               for a in review.result.attempts],
            "has_model": has_model, "agent_model": str(model_dir.relative_to(TWIN_ROOT)) if has_model else None}


# ---------------------------------------------------------------------------------------------------------
# 2. Model comparison with expected_changes
# ---------------------------------------------------------------------------------------------------------
def compare_changes(gt: Path, agent_dir: Path) -> dict:
    from twin import models
    from twin.check import _line, parameter_changes
    from twin.schema import load_dataset
    base = load_dataset(DATASET)
    sc = models.load_scenario(agent_dir)
    real = load_dataset(sc.data) if sc.data else base
    ch = parameter_changes(base, sc, real)["_rows"]
    expected = json.loads((gt / "entry.json").read_text())["expected_changes"]
    out = {}
    for side, key in (("planner", "planner_parameters"), ("world", "world_parameters")):
        got, want = {_line(r) for r in ch[side]}, set(expected[key])
        both = got & want
        out[side] = {"expected": len(want), "agent": len(got), "matching": len(both),
                     "precision": round(len(both) / len(got), 4) if got else (1.0 if not want else 0.0),
                     "recall": round(len(both) / len(want), 4) if want else 1.0,
                     "exact": got == want,
                     "missing_examples": sorted(want - got)[:10], "extra_examples": sorted(got - want)[:10]}
    return out


# ---------------------------------------------------------------------------------------------------------
# 3. Scoring in the hidden true world
# ---------------------------------------------------------------------------------------------------------
def task_sim(gt_model: str, planner_dir: str, seed: int, known_from: int, num: str = "",
             hold_from: int | None = None) -> dict:
    """One seed: true world (gt_model's world.py + data), planner = base engine before known_from, then the
    engine (and data) in planner_dir. Same demand draws as twin.scenarios._one_run with run number 0.
    hold_from: if given, NO orders are placed in periods hold_from .. known_from - 1 (the team knows a rule
    applies but has no plan yet, so it stops ordering rather than break the rule)."""
    from twin import demand as demand_mod
    from twin import models
    from twin.planner import RollingPlanner
    from twin.scenarios import View
    from twin.schema import load_dataset
    from twin.simulation import run_once

    class HoldPlanner(RollingPlanner):
        def plan(self, t, inventory, pipeline):
            if hold_from is not None and hold_from <= t < known_from:
                self.log.append({"period": t, "objective": None, "ordered": 0.0})
                return {}
            return super().plan(t, inventory, pipeline)

    base = load_dataset(DATASET)
    gt = models.load_scenario(gt_model)
    real = load_dataset(gt.data) if gt.data else base
    pl = models.load_scenario(planner_dir)
    pl_net = load_dataset(pl.data) if pl.data else base
    z = demand_mod.shocks(base, seed, [p for (_, p) in real.demand_pairs()])
    view = View(models.BASE_ENGINE, base, pl.engine, pl_net, known_from)
    o = run_once(real, gt.world, HoldPlanner(view), z, seed)
    return {"cost": o["overall_cost"], "fill_rate": o["fill_rate"], "lost_units": o["lost_units"],
            "products_stocked_out": sum(1 for v in o["lost_by_product"].values() if v > 1e-6),
            "refused_units": o["refused_units"], "purchase_cost": o["purchase_cost"],
            "rule_violation": violations(num, o["orders_requested"], base),
            "lost": list(o["trace"]["lost"]), "demand": list(o["trace"]["demand"])}


def stored_mode(gt: Path, mode: str) -> list[dict]:
    """baseline / do_nothing / recovery (= oracle) per seed, from the entry's files (same metrics + traces)."""
    e = json.loads((gt / "entry.json").read_text())
    tr = json.loads((gt / "simulation_traces.json").read_text())
    out = []
    for r in e["simulation"][mode]["per_seed"]:
        t = tr[mode][str(r["seed"])]
        out.append({"cost": r["cost"], "fill_rate": r["fill_rate"], "lost_units": r["lost_units"],
                    "products_stocked_out": r["products_stocked_out"], "lost": t["lost"], "demand": t["demand"]})
    return out


def paired(a: list[dict], b: list[dict], field: str) -> dict:
    """b - a per seed (common random numbers), mean and std over seeds."""
    d = np.array([y[field] - x[field] for x, y in zip(a, b)], dtype=float)
    return {"mean": round(float(d.mean()), 4), "std": round(float(d.std(ddof=1)), 4),
            "min": round(float(d.min()), 4), "max": round(float(d.max()), 4)}


def main() -> None:
    from build_supplygraph import SEEDS, seed_metrics, summary
    ap = argparse.ArgumentParser()
    ap.add_argument("entries", nargs="+", help="entry numbers, e.g. 0001 0007 0014")
    ap.add_argument("--skip-agent", action="store_true", help="reuse agent_run.json and agent_model/")
    a = ap.parse_args()
    ctx = multiprocessing.get_context("spawn")
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. agents, one process each
    runs = {}
    if a.skip_agent:
        for n in a.entries:
            runs[n] = json.loads((OUT / entry_folder(n).name / "agent_run.json").read_text())
    else:
        with ProcessPoolExecutor(max_workers=min(len(a.entries), AGENT_PROCESSES), mp_context=ctx) as ex:
            for n, r in zip(a.entries, ex.map(task_agent, a.entries)):
                runs[n] = r
                print(f"{n}: agent {r['status']} in {r['seconds']:.0f} s, rounds {len(r['rounds'])}", flush=True)

    # 2. change comparison
    for n, r in runs.items():
        if r["has_model"]:
            r["change_match"] = compare_changes(entry_folder(n), TWIN_ROOT / r["agent_model"])
        (OUT / r["entry"] / "agent_run.json").write_text(json.dumps(r, indent=2) + "\n")

    # 3. simulations: agent and human for every seed; one oracle sanity run per entry
    jobs = []
    for n, r in runs.items():
        if not r["has_model"]:
            continue
        gt = entry_folder(n)
        start = json.loads((gt / "entry.json").read_text())["template"]["start_period"]
        hold = start if stops_without_plan(gt) else None
        for label, delay in (("agent", AGENT_DELAY), ("human", HUMAN_DELAY)):
            for s in SEEDS:
                jobs.append((n, label, s, str(gt / "model"), str(TWIN_ROOT / r["agent_model"]), start + delay, hold))
        if n in RULES:      # rule entries: oracle and nominal orders on every seed, to compare violations
            for s in SEEDS:
                jobs.append((n, "oracle_check", s, str(gt / "model"), str(gt / "model"), start, None))
                jobs.append((n, "nominal_orders", s, str(gt / "model"), str(gt / "model"), 10**9, None))
        else:
            jobs.append((n, "oracle_check", SEEDS[0], str(gt / "model"), str(gt / "model"), start, None))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=ctx) as ex:
        futs = [ex.submit(task_sim, gm, pd, s, kf, n, hold) for (n, _, s, gm, pd, kf, hold) in jobs]
        results = [f.result() for f in futs]
    print(f"simulations: {len(jobs)} runs in {time.time() - t0:.0f} s", flush=True)

    index = []
    for n, r in runs.items():
        gt = entry_folder(n)
        e = json.loads((gt / "entry.json").read_text())
        start = e["template"]["start_period"]
        res = {"entry": gt.name, "classes": e["classes"], "window": [start, e["template"]["end_period"]],
               "delivered_by_system": r["status"] == "approved",   # only an approved draft reaches the user
               "agent_status": r["status"], "agent_seconds": r["seconds"]}
        if r["has_model"]:
            got = {lab: [x for (nn, l, s, *_), x in zip(jobs, results) if nn == n and l == lab]
                   for lab in ("agent", "human", "oracle_check", "nominal_orders")}
            modes = {"baseline": stored_mode(gt, "baseline"), "do_nothing": stored_mode(gt, "do_nothing"),
                     "oracle": stored_mode(gt, "recovery"), "agent": got["agent"], "human": got["human"]}
            nominal = modes["baseline"]
            per_seed = {m: [dict(seed=s, **seed_metrics(v, nominal[i], start)) for i, (s, v) in
                            enumerate(zip(SEEDS, vals))] for m, vals in modes.items()}
            stored_oracle = modes["oracle"][0]["cost"]
            res.update({
                "known_from": {"oracle": start, "agent": start + AGENT_DELAY, "human": start + HUMAN_DELAY},
                "before_plan": "no orders" if stops_without_plan(gt) else "baseline plan continues",
                "oracle_reproduced": abs(got["oracle_check"][0]["cost"] - stored_oracle) <= 1e-6 * stored_oracle,
                "change_match": r.get("change_match"),
                "summary": {m: summary(v) for m, v in per_seed.items()},
                "refused_units_mean": {m: round(float(np.mean([x["refused_units"] for x in got[m]])), 4)
                                       for m in ("agent", "human")},
                # positive = the agent (1 day) is better than the human team (5 days)
                "agent_vs_human": {"cost_saved": paired(modes["agent"], modes["human"], "cost"),
                                   "lost_units_avoided": paired(modes["agent"], modes["human"], "lost_units"),
                                   "fill_rate_gain": paired(modes["human"], modes["agent"], "fill_rate")},
                "agent_vs_do_nothing": {"cost_saved": paired(modes["agent"], modes["do_nothing"], "cost"),
                                        "lost_units_avoided": paired(modes["agent"], modes["do_nothing"], "lost_units")},
                "per_seed": per_seed,
            })
            if n in RULES:
                # do_nothing replays the nominal orders, so its violations are the nominal plan's
                vio = {"do_nothing": got["nominal_orders"], "oracle": got["oracle_check"],
                       "agent": got["agent"], "human": got["human"]}
                res["rule_violation"] = {
                    m: {"unit": runs_[0]["rule_violation"]["unit"],
                        "excess_mean": round(float(np.mean([x["rule_violation"]["excess"] for x in runs_])), 4),
                        "excess_std": round(float(np.std([x["rule_violation"]["excess"] for x in runs_], ddof=1)), 4),
                        "periods_violated_mean": round(float(np.mean([len(x["rule_violation"]["periods_violated"])
                                                                      for x in runs_])), 2),
                        "periods_violated_seed_%d" % SEEDS[0]: runs_[0]["rule_violation"]["periods_violated"]}
                    for m, runs_ in vio.items()}
                for m in ("agent", "human"):
                    for row, x in zip(res["per_seed"][m], vio[m]):
                        row["rule_violation"] = x["rule_violation"]["excess"]
            traces = {m: {str(s): {"lost": v["lost"], "demand": v["demand"]} for s, v in zip(SEEDS, modes[m])}
                      for m in ("agent", "human")}
            (OUT / gt.name / "evaluation_traces.json").write_text(json.dumps(traces) + "\n")
        (OUT / gt.name / "evaluation.json").write_text(json.dumps(res, indent=2) + "\n")
        row = {k: res[k] for k in ("entry", "classes", "window", "agent_status", "agent_seconds", "delivered_by_system")}
        if "summary" in res:
            row["fill_rate_mean"] = {m: res["summary"][m]["fill_rate"]["mean"] for m in res["summary"]}
            row["cost_mean"] = {m: round(res["summary"][m]["cost"]["mean"]) for m in res["summary"]}
            row["agent_vs_human_cost_saved"] = res["agent_vs_human"]["cost_saved"]["mean"]
            row["agent_vs_human_lost_units_avoided"] = res["agent_vs_human"]["lost_units_avoided"]["mean"]
            row["changes_exact"] = {s: res["change_match"][s]["exact"] for s in ("planner", "world")}
            row["oracle_reproduced"] = res["oracle_reproduced"]
            if "rule_violation" in res:
                row["rule_violation_excess_mean"] = {m: v["excess_mean"] for m, v in res["rule_violation"].items()}
        index.append(row)
        print(json.dumps(row), flush=True)
    path = OUT.parent / f"index_{INSTANCE}.json"
    old = {r["entry"]: r for r in json.loads(path.read_text())} if path.exists() else {}
    old.update({r["entry"]: r for r in index})
    path.write_text(json.dumps(sorted(old.values(), key=lambda r: r["entry"]), indent=2) + "\n")


if __name__ == "__main__":
    main()
