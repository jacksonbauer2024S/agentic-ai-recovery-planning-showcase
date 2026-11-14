"""Run the three scenarios for one disruption scenario and aggregate them into sim_results.json.

HOW TO READ THIS FILE
  `run()` is the entry point (the command line calls it). It:
    1. loads the base dataset and the scenario folder (template + edited model files, see models.py),
    2. makes one task per run number,
    3. runs the tasks, in parallel worker processes when possible; `_one_run` simulates one run number's
       three scenarios in order (nominal first, because "do nothing" replays nominal's orders),
    4. averages each scenario's runs with `aggregate()`,
    5. returns everything as one dict, which the command line saves as sim_results.json.

  scenario    real world (simulation)          orders come from
  nominal     base world.py, base data         rolling LP with the base optimization_engine.py
  do_nothing  scenario world.py (+ its data)   the nominal scenario's orders of the same run, replayed
                                               unchanged (the plan made for normal conditions is kept)
  recovery    scenario world.py (+ its data)   rolling LP: base engine before known_from_period, the scenario's
                                               edited engine (and data) from then on
The real suppliers confirm only what they can (world.confirm_orders), so in "do nothing" part of the replayed
orders may be refused during the disruption.

All three use the same demand draws in each run (common random numbers), so differences come from the
disruption and the planning, not from luck.
"""
from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import demand as demand_mod
from . import models
from .planner import FixedPlanner, RollingPlanner
from .schema import Network, load_dataset
from .simulation import run_once

SIMULATOR = "supplynetpy 0.5.1 + rolling LP (HiGHS)"   # written into the results for traceability


def _mean(vals):
    """Average of a list, rounded to 4 decimals (keeps the JSON readable and stable)."""
    return round(float(np.mean(vals)), 4)


def aggregate(runs: list[dict], seed: int) -> dict:
    """Combine the per-run results of one scenario into averages (plus a cost spread)."""
    overall = [r["overall_cost"] for r in runs]
    # Helpers for the dict-valued results (per supplier / product / warehouse):
    keys = lambda f: sorted({k for r in runs for k in r[f]})                       # all keys seen in any run
    by = lambda f: {k: _mean([r[f].get(k, 0.0) for r in runs]) for k in keys(f)}   # mean per key
    lost_p, dem_p = by("lost_by_product"), by("demand_by_product")
    lost_w, dem_w = by("lost_by_warehouse"), by("demand_by_warehouse")
    H = len(runs[0]["trace"]["lost"])
    return {
        "runs": len(runs), "seed": seed, "simulator": SIMULATOR,
        "overall_cost_mean": _mean(overall),
        # 5th and 95th percentiles: the range the total cost falls in for 90% of runs
        "overall_cost_p5_p95": [round(float(np.percentile(overall, 5)), 4), round(float(np.percentile(overall, 95)), 4)],
        "purchase_cost_mean": _mean([r["purchase_cost"] for r in runs]),
        "holding_cost_mean": _mean([r["holding_cost"] for r in runs]),
        "lost_demand_units_mean": _mean([r["lost_units"] for r in runs]),
        "lost_demand_cost_mean": _mean([r["lost_cost"] for r in runs]),
        "demand_units_mean": _mean([r["demand_units"] for r in runs]),
        # units the suppliers refused because orders exceeded their real capacity (0 when the planner knows it)
        "refused_units_mean": _mean([r["refused_units"] for r in runs]),
        "fill_rate_mean": round(float(np.mean([r["fill_rate"] for r in runs])), 6),
        "units_received_by_supplier": by("received_by_supplier"),
        # Fill rate = 1 - lost / demand, computed from the averaged totals
        "fill_rate_by_product": {p: round(1 - lost_p[p] / dem_p[p], 6) if dem_p[p] else 1.0 for p in dem_p},
        "fill_rate_by_warehouse": {w: round(1 - lost_w[w] / dem_w[w], 6) if dem_w[w] else 1.0 for w in dem_w},
        # Average value of each period, for the time-series panels of the figure
        "per_period_mean": {k: [_mean([r["trace"][k][t] for r in runs]) for t in range(H)]
                            for k in ("demand", "lost", "received", "inventory", "refused")},
    }


class View:
    """What a rolling planner uses in period t: (engine file, network). A class so it can go to worker processes."""

    def __init__(self, base_engine, base_net: Network, engine, net: Network, known_from: int):
        self.before, self.after, self.known_from = (str(base_engine), base_net), (str(engine), net), known_from

    def __call__(self, t: int):
        return self.after if t >= self.known_from else self.before


SCENARIOS = ("nominal", "do_nothing", "recovery")


def _one_run(task):
    """Simulate the three scenarios of one run number (executed inside a worker process).

    Nominal runs first: its orders (before supplier confirmation) are what "do nothing" replays.
    Run r uses seed + r for its demand shocks in every scenario: the common random numbers.
    """
    r, seed, base, sc, real = task
    z = demand_mod.shocks(base, seed + r, [p for (_, p) in real.demand_pairs()])
    nominal_view = View(models.BASE_ENGINE, base, models.BASE_ENGINE, base, 10**9)
    recovery_view = View(models.BASE_ENGINE, base, sc.engine, real, sc.known_from)
    out = {}
    out["nominal"] = run_once(base, models.BASE_WORLD, RollingPlanner(nominal_view), z, seed + r, record=(r == 0))
    out["do_nothing"] = run_once(real, sc.world, FixedPlanner(out["nominal"]["orders_requested"]), z, seed + r,
                                 record=(r == 0))
    out["recovery"] = run_once(real, sc.world, RollingPlanner(recovery_view), z, seed + r, record=(r == 0))
    for o in out.values():
        o.pop("orders_requested")      # internal hand-over only; not part of the results
    return r, out


def run(dataset: str | Path, scenario: str | Path, runs: int | None = None, seed: int | None = None,
        workers: int | None = None) -> dict:
    """dataset: base dataset folder; scenario: scenario folder (models.py).
    workers: parallel processes (default: CPU count - 1). Results do not depend on it."""
    # 1. base data, scenario folder, and the real-world data of the scenario
    from .check import parameter_changes      # imported here: check.py itself imports this module
    base = load_dataset(dataset)
    sc = models.load_scenario(scenario)
    problems = models.template_problems(sc.template, base.params["horizon_periods"])
    if problems:
        raise ValueError("; ".join(problems))
    real = load_dataset(sc.data) if sc.data else base
    template = sc.template
    sim = base.params["simulation"]
    runs = runs if runs is not None else int(sim["runs"])      # command-line value wins over params.json
    seed = seed if seed is not None else int(sim["seed"])

    # 2-3. one task per run number; run them in parallel or one by one
    tasks = [(r, seed, base, sc, real) for r in range(runs)]
    workers = workers if workers is not None else max(1, (os.cpu_count() or 2) - 1)
    if workers > 1:
        # "spawn" starts each worker as a fresh Python process (safer than "fork" with multi-threaded libraries)
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            done = list(ex.map(_one_run, tasks))
    else:
        done = [_one_run(t) for t in tasks]

    # 4. average each scenario's runs (sorted by run number, so the result never depends on worker timing)
    results, orders = {}, {}
    for name in SCENARIOS:
        per_run = [out[name] for r, out in sorted(done, key=lambda x: x[0])]
        orders[name] = per_run[0].pop("orders_by_supplier_period")   # order details kept for run 1 only
        results[name] = aggregate(per_run, seed)

    # 5. the sim_results.json structure
    nom, dn, rec = results["nominal"], results["do_nothing"], results["recovery"]
    rnd = lambda v: round(v, 6)
    return {
        "dataset": base.name,
        "size": {"products": len(base.products), "suppliers": len(base.suppliers),
                 "warehouses": len(base.warehouses), "routes": len(base.routes()),
                 "periods": base.params["horizon_periods"], "period_length_days": base.period_days},
        "disruption_name": template["disruption_name"],
        "disruption_template": template,
        # Which model files ran (content hashes): every number below traces back to these exact versions.
        "model_version": {
            "base_optimization_engine": models.file_hash(models.BASE_ENGINE),
            "base_world": models.file_hash(models.BASE_WORLD),
            "scenario_optimization_engine": models.file_hash(sc.engine),
            "scenario_world": models.file_hash(sc.world),
            "scenario_data": str(sc.data) if sc.data else None,
        },
        # What the edited files change, computed by evaluating every parameter function (check.py).
        "model_changes": {k: v for k, v in parameter_changes(base, sc, real).items() if k != "_rows"},
        "scenarios": results,
        # Headline comparisons. Positive "avoided" = re-planning saved that many units; negative cost
        # change vs do nothing = re-planning was cheaper.
        "comparison": {
            "lost_demand_units_avoided_vs_do_nothing": rnd(dn["lost_demand_units_mean"] - rec["lost_demand_units_mean"]),
            "overall_cost_change_vs_do_nothing": rnd(rec["overall_cost_mean"] - dn["overall_cost_mean"]),
            "overall_cost_change_vs_nominal": rnd(rec["overall_cost_mean"] - nom["overall_cost_mean"]),
            "fill_rate_change_vs_do_nothing": rnd(rec["fill_rate_mean"] - dn["fill_rate_mean"]),
        },
        "orders_first_run": orders,   # "supplier|period" -> units ordered, per scenario (run 1)
    }
