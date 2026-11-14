"""Deterministic checks of a scenario folder, run before the skeptic sees the modeler's edit.

HOW TO READ THIS FILE
  `check()` is the entry point (python -m twin.cli check --dataset D --scenario S). It returns a report
  dict with "ok", "errors", "warnings" and the facts the skeptic and interpreter need:
    1. template      required fields, periods inside the horizon
    2. files         only allowed files; both model files compile, import and keep the base functions
    3. data          the optional data copy loads and passes the dataset checks
    4. changes       `parameter_changes()`: every parameter function of the base and the edited files is
                     evaluated for every ID and period, and the differences are listed as ranges
                     ("offer_capacity[S2,P1] periods 3-8: 80 -> 40"), together with
                       - changed_functions: functions whose code differs from the base (also catches edits
                         that are not parameters, e.g. extra_constraints or solve_window itself)
                       - belief_vs_truth: where the informed planner's belief differs from the real world
    5. value checks  lead times whole and >= 1, capacities / prices / demand not negative
    6. test run      one simulation run of all three scenarios; an infeasible LP is reported with the names
                     of the conflicting constraints, never relaxed
  Errors block the scenario; warnings are for the skeptic to judge (for example a change outside the
  disruption window, which may be a deliberate ramp-up).
"""
from __future__ import annotations

import ast
import py_compile
import time
import traceback
from pathlib import Path

from . import models
from .schema import Network, load_dataset

ALLOWED = {"template.json", "optimization_engine.py", "world.py", "data", "notes.md", "__pycache__"}
MAX_LISTED = 200        # longest list of changes written into a report


# ---- parameter domains: which keys each parameter function is evaluated for
def _domains(net: Network) -> dict[str, list[tuple]]:
    P = net.periods
    return {
        "offer_t": [(s, p, t) for (s, p) in net.offers for t in P],
        "lane_t": [(s, w, t) for (s, w) in net.lanes for t in P],
        "pair_t": [(w, p, t) for (w, p) in net.demand_pairs() for t in P],
        "supplier_t": [(s, t) for s in net.suppliers for t in P],
        "warehouse_t": [(w, t) for w in net.warehouses for t in P],
        "route_t": [(s, p, w, t) for (s, p, w) in net.routes() for t in P],
        "product": [(p,) for p in net.products],
        "pair": [(w, p) for (w, p) in net.demand_pairs()],
    }


ENGINE_PARAMS = {"unit_price": "offer_t", "transport_cost": "lane_t", "lead_time": "lane_t",
                 "demand_forecast": "pair_t", "holding_cost": "product", "lost_sale_penalty": "product",
                 "offer_capacity": "offer_t", "supplier_capacity": "supplier_t",
                 "warehouse_capacity": "warehouse_t", "route_available": "route_t"}
WORLD_PARAMS = {"unit_price": "offer_t", "transport_cost": "lane_t", "lead_time": "lane_t",
                "demand_mean": "pair_t", "demand_sd": "pair_t", "holding_cost": "product",
                "lost_sale_penalty": "product", "offer_capacity": "offer_t", "supplier_capacity": "supplier_t",
                "route_open": "route_t", "initial_inventory": "pair"}


def _evaluate(mod, net: Network, params: dict) -> dict:
    """{function: {key: value}} for every parameter of a model file on a network (errors kept as text)."""
    dom = _domains(net)
    out = {}
    for f, d in params.items():
        fn = getattr(mod, f)
        vals = {}
        for key in dom[d]:
            try:
                vals[key] = fn(net, *key)
            except Exception as e:           # an edit that crashes for some key is itself a finding
                vals[key] = f"ERROR {type(e).__name__}: {e}"
        out[f] = vals
    return out


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.6g}"
    return "absent" if v is _ABSENT else repr(v) if isinstance(v, str) else str(v)


_ABSENT = object()


def _diff(old: dict, new: dict) -> list[dict]:
    """Differences between two evaluations, with consecutive periods of the same change merged into ranges."""
    rows = []
    for f in new:
        a, b = old.get(f, {}), new[f]
        changed = {}
        for key in sorted(set(a) | set(b), key=str):
            va, vb = a.get(key, _ABSENT), b.get(key, _ABSENT)
            same = (va == vb) or (isinstance(va, float) and isinstance(vb, float) and abs(va - vb) <= 1e-9 * max(1, abs(va)))
            if not same:
                timed = isinstance(key[-1], int)
                ident, t = (key[:-1], key[-1]) if timed else (key, None)
                changed.setdefault((ident, _fmt(va), _fmt(vb)), []).append(t)
        for (ident, va, vb), ts in changed.items():
            rows.append({"function": f, "key": ",".join(ident), "periods": _ranges(ts), "base": va, "new": vb,
                         "first": None if ts[0] is None else min(ts), "last": None if ts[0] is None else max(ts)})
    rows.sort(key=lambda r: (r["function"], r["key"], r["first"] if r["first"] is not None else -1))
    return rows


def _ranges(ts: list) -> str:
    """[3,4,5,8] -> '3-5, 8'; [None] -> 'all' (parameters without a period)."""
    if ts == [None]:
        return "all"
    ts, out, i = sorted(ts), [], 0
    while i < len(ts):
        j = i
        while j + 1 < len(ts) and ts[j + 1] == ts[j] + 1:
            j += 1
        out.append(f"{ts[i]}" if i == j else f"{ts[i]}-{ts[j]}")
        i = j + 1
    return ", ".join(out)


def _line(r: dict) -> str:
    return f"{r['function']}[{r['key']}] periods {r['periods']}: {r['base']} -> {r['new']}"


def changed_functions(base: Path, edited: Path) -> list[str]:
    """Top-level functions / assignments whose code differs from the base copy (added and removed included)."""
    def defs(path):
        tree = ast.parse(Path(path).read_text())
        out = {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                out[node.name] = ast.dump(node)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                out[ast.unparse(node.targets[0] if isinstance(node, ast.Assign) else node.target)] = ast.dump(node)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                out[f"import: {ast.unparse(node)}"] = ast.dump(node)
        return out
    a, b = defs(base), defs(edited)
    return ([f"changed {k}" for k in b if k in a and a[k] != b[k]] + [f"added {k}" for k in b if k not in a]
            + [f"removed {k}" for k in a if k not in b])


def parameter_changes(base: Network, sc: models.Scenario, real: Network) -> dict:
    """What the scenario changes, as facts computed from the files (written into sim_results.json too)."""
    be, bw = models.load(models.BASE_ENGINE), models.load(models.BASE_WORLD)
    se, sw = models.load(sc.engine), models.load(sc.world)
    planner = _diff(_evaluate(be, base, ENGINE_PARAMS), _evaluate(se, real, ENGINE_PARAMS))
    world = _diff(_evaluate(bw, base, WORLD_PARAMS), _evaluate(sw, real, WORLD_PARAMS))
    # Belief vs truth from the moment the planner knows: same-named parameters of the two edited files.
    e, w = _evaluate(se, real, ENGINE_PARAMS), _evaluate(sw, real, WORLD_PARAMS)
    pairs = {"unit_price": "unit_price", "transport_cost": "transport_cost", "lead_time": "lead_time",
             "holding_cost": "holding_cost", "lost_sale_penalty": "lost_sale_penalty",
             "offer_capacity": "offer_capacity", "supplier_capacity": "supplier_capacity",
             "route_available": "route_open"}
    keep = lambda vals: {k: v for k, v in vals.items() if not isinstance(k[-1], int) or k[-1] >= sc.known_from}
    belief = _diff({f"{a} (world: {b})": keep(w[b]) for a, b in pairs.items()},
                   {f"{a} (world: {b})": keep(e[a]) for a, b in pairs.items()})
    cut = lambda rows: [_line(r) for r in rows[:MAX_LISTED]] + ([f"... {len(rows) - MAX_LISTED} more"]
                                                              if len(rows) > MAX_LISTED else [])
    return {
        "changed_functions": {"optimization_engine.py": changed_functions(models.BASE_ENGINE, sc.engine),
                              "world.py": changed_functions(models.BASE_WORLD, sc.world)},
        "planner_parameters": cut(planner),     # base engine on base data -> edited engine on scenario data
        "world_parameters": cut(world),         # base world on base data -> edited world on scenario data
        # Periods >= known_from_period. Base world -> informed planner: "base" is the truth, "new" the belief.
        "belief_vs_truth": cut(belief),
        "_rows": {"planner": planner, "world": world, "belief": belief},
    }


def _value_problems(mod, net: Network, params: dict, label: str) -> list[str]:
    """Values no model can use: errors, lead times that are not whole numbers >= 1, negative numbers."""
    errs = []
    for f, vals in _evaluate(mod, net, params).items():
        bad = []
        for key, v in vals.items():
            if isinstance(v, str) and v.startswith("ERROR"):
                bad.append(f"{key}: {v}")
            elif f == "lead_time" and (not isinstance(v, int) or isinstance(v, bool) or v < 1):
                bad.append(f"{key}: {v!r} (must be a whole number >= 1)")
            elif f in ("route_available", "route_open") and not isinstance(v, bool):
                bad.append(f"{key}: {v!r} (must be True or False)")
            elif f not in ("route_available", "route_open") and v is not None and not isinstance(v, str) and v < 0:
                bad.append(f"{key}: {v!r} (negative)")
        if bad:
            errs.append(f"{label}.{f}() returns unusable values for {len(bad)} keys, e.g. {bad[0]}")
    return errs


def check(dataset: str | Path, scenario: str | Path, test_run: bool = True) -> dict:
    """Run all checks; returns the report (also written as check_report.json by the command line)."""
    from .scenarios import _one_run          # imported here: scenarios.py imports this module
    rep = {"ok": False, "dataset": str(dataset), "scenario": str(scenario), "errors": [], "warnings": []}
    err, warn = rep["errors"].append, rep["warnings"].append
    folder = Path(scenario)
    base = load_dataset(dataset)
    H = base.params["horizon_periods"]

    # 1. template
    try:
        sc = models.load_scenario(folder)
    except Exception as e:
        err(f"cannot read the scenario folder: {e}")
        return rep
    for e in models.template_problems(sc.template, H):
        err(e)

    # 2. files (a broken file stops the check here; template problems do not)
    n_template = len(rep["errors"])
    for f in folder.iterdir():
        if f.name not in ALLOWED:
            err(f"file not allowed in a scenario folder: {f.name} (allowed: {', '.join(sorted(ALLOWED - {'__pycache__'}))})")
    for path, ref, req in ((sc.engine, models.BASE_ENGINE, models.ENGINE_FUNCS),
                           (sc.world, models.BASE_WORLD, models.WORLD_FUNCS)):
        try:
            py_compile.compile(str(path), doraise=True)
            for e in models.signature_problems(path, ref, req):
                err(e)
        except py_compile.PyCompileError as e:
            err(f"{path.name} does not compile: {e.msg.strip()}")
        except Exception as e:
            err(f"{path.name} cannot be imported: {type(e).__name__}: {e}")
    if len(rep["errors"]) > n_template:
        return rep

    # 3. data
    try:
        real = load_dataset(sc.data) if sc.data else base
    except Exception as e:
        err(f"scenario data/ does not load: {e}")
        return rep
    if real.params["horizon_periods"] != H:
        err("scenario data/ must keep the base horizon_periods")
        return rep

    # 4. changes
    ch = parameter_changes(base, sc, real)
    rows = ch.pop("_rows")
    rep["changes"] = ch
    nothing = (not ch["changed_functions"]["optimization_engine.py"] and not ch["changed_functions"]["world.py"]
               and sc.data is None)
    if nothing:
        err("the scenario changes nothing: both model files are identical to the base copies and there is no data/")
    if not ch["changed_functions"]["world.py"] and sc.data is None:
        warn("world.py is unchanged: the disruption does not happen in the simulation (only the planner's belief changes)")
    if not ch["changed_functions"]["optimization_engine.py"] and sc.data is None:
        warn("optimization_engine.py is unchanged: the recovery planner plans exactly like the nominal one")
    a, b = int(sc.template.get("start_period") or 0), int(sc.template.get("end_period") or H - 1)
    for kind, rs in (("world", rows["world"]), ("planner", rows["planner"])):
        out = [r for r in rs if r["first"] is not None and (r["first"] < a or r["last"] > b)]
        if out:
            warn(f"{len(out)} {kind} parameter changes fall outside the disruption window {a}-{b}, e.g. {_line(out[0])}")
    early = [r for r in rows["world"] if r["first"] is not None and r["first"] < sc.known_from]
    if early and sc.known_from > a:
        warn(f"the world changes before the planner knows (known_from_period {sc.known_from}); intended if "
             f"the disruption is discovered late")
    if rows["belief"]:
        warn(f"from period {sc.known_from} the informed planner's belief differs from the real world in "
             f"{len(rows['belief'])} places, e.g. {_line(rows['belief'][0])} (base = truth, new = belief)")

    # 5. value checks
    for e in (_value_problems(models.load(sc.engine), real, ENGINE_PARAMS, "optimization_engine")
              + _value_problems(models.load(sc.world), real, WORLD_PARAMS, "world")):
        err(e)
    L = real.params["lookahead_periods"]
    longest = max((v for v in _evaluate(models.load(sc.engine), real, {"lead_time": "lane_t"})["lead_time"].values()
                   if isinstance(v, int)), default=0)
    if longest >= L:
        warn(f"a planner lead time reaches {longest} periods, not shorter than the lookahead ({L}): orders on that "
             f"lane can never arrive inside a planning window, so the planner will not use it")

    # 6. test run: one run of the three scenarios, exactly as the real run does it
    if test_run and not rep["errors"]:
        t0 = time.time()
        try:
            _, out = _one_run((0, int(base.params["simulation"]["seed"]), base, sc, real))
            rep["test_run"] = {"seconds": round(time.time() - t0, 1), **{
                k: {"fill_rate": round(v["fill_rate"], 4), "lost_units": round(v["lost_units"], 2),
                    "overall_cost": round(v["overall_cost"], 2), "refused_units": round(v["refused_units"], 2)}
                for k, v in out.items()}}
        except Exception as e:
            conflict = getattr(e, "conflict", None)
            err(f"test run failed: {type(e).__name__}: {e}")
            rep["test_run"] = {"failed": True, "conflicting_constraints": conflict,
                               "traceback_tail": traceback.format_exc().splitlines()[-6:]}
    rep["ok"] = not rep["errors"]
    return rep
