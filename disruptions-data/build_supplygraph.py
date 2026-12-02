"""Build the medium-supplygraph disruption entries in disruptions-data/ (format: ../disruption_types.yaml).

HOW TO READ THIS FILE
  ENTRIES      one dict per example disruption: the report, its labels, the confirmed template, and the
               model edit (function bodies for optimization_engine.py and world.py, optional data/ rows).
               The edits are written the way the modeler agent writes them (AGENT_GUIDE.md); they are the
               ground truth of the entry.
  build()      for every entry: copy the base model files into <entry>/model/, apply the edit, run the twin's
               check, the 10-seed simulation (nominal = baseline, do_nothing, recovery) and the LP reference,
               then write entry.json, check_report.json and simulation_traces.json.

  python disruptions-data/build_supplygraph.py            (from digital_twin/, with the project .venv)

Everything runs through the twin's own code (twin.check.check, twin.scenarios._one_run, the engine's
solve_window); nothing here changes how the twin models or simulates.
"""
from __future__ import annotations

import ast
import hashlib
import json
import multiprocessing
import os
import shutil
import sys
import textwrap
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent            # disruptions-data/
TWIN_ROOT = ROOT.parent                           # digital_twin/
sys.path.insert(0, str(TWIN_ROOT))

import numpy as np                                # noqa: E402

from twin import models                           # noqa: E402

DATASET = TWIN_ROOT / "datasets" / "medium-supplygraph"
INSTANCE = "medium-supplygraph"
OUT = ROOT / INSTANCE
SEEDS = [11, 23, 37, 41, 53, 67, 79, 83, 97, 101]     # disruption_types.yaml seeds.values
MODES = {"baseline": "nominal", "do_nothing": "do_nothing", "recovery": "recovery"}   # spec name -> twin name
FILL_TOL = 0.001          # a period counts as below baseline when its fill rate is > 0.1 point under baseline's
SPEC_FIELDS = ("cost", "fill_rate", "lost_units", "products_stocked_out", "days_below_baseline_fill",
               "resilience_loss_area", "time_to_recover")


# ---------------------------------------------------------------------------------------------------------
# Edit snippets. {T} is the period name: k in the engine, t in the world.
# ---------------------------------------------------------------------------------------------------------
def offer_cap_body(cond: str, ret: str, note: str) -> str:
    return f'''
cap = net.offers[(s, p)]["capacity"]
# DISRUPTION EDIT: {note}
if cap is not None and {cond}:
    return {ret}
return cap
'''


def supplier_cap_body(cond: str, ret: str, note: str) -> str:
    return f'''
cap = net.suppliers[s]["total_capacity"]
# DISRUPTION EDIT: {note}
if cap is not None and {cond}:
    return {ret}
return cap
'''


def both(**funcs) -> dict:
    """The same body in both files (world names: route_available -> route_open)."""
    world_name = {"route_available": "route_open"}
    return {"engine": dict(funcs), "world": {world_name.get(f, f): b for f, b in funcs.items()}}


def ramp_body(read: str, note: str) -> str:
    return f'''
cap = {read}
# DISRUPTION EDIT: {note}
if cap is not None and s == "PL2117":
    if 10 <= {{T}} <= 16:
        return cap * (1 - 25 / 100)
    if 17 <= {{T}} <= 23:
        return cap * (1 - 50 / 100)
    if 24 <= {{T}} <= 30:
        return cap * (1 - 75 / 100)
return cap
'''


def route_body(cond: str, note: str) -> str:
    return f'''
# DISRUPTION EDIT: {note}
if {cond}:
    return False
return True
'''


def lead_body(cond: str, extra: int, note: str) -> str:
    return f'''
lead = net.lanes[(s, w)]["lead"]
# DISRUPTION EDIT: {note}
if {cond}:
    return lead + {extra}
return lead
'''


HEAT = "heatwave: demand for every S-group product +50% in periods 9-22 (sd scaled with the mean)"
HEAT_COND = 'net.products[p]["group"] == "S" and 9 <= {T} <= 22'


def add_rows(rows: dict):
    """data/ edit: copy the dataset's CSVs and params, then append rows {file: [csv lines]}."""
    def apply(data: Path):
        data.mkdir()
        for f in DATASET.iterdir():
            if f.suffix in (".csv", ".json", ".md"):
                shutil.copy(f, data / f.name)
        for name, lines in rows.items():
            with open(data / name, "a") as fh:
                for line in lines:
                    fh.write(line + "\n")
    return apply


WAREHOUSES = ["SL130", "SL330", "SL1130", "SL1230", "SL1430", "SL1530", "SL1630", "SL1730", "SL1830",
              "SL1930", "SL2030", "SL2130", "SL2230"]

# ---------------------------------------------------------------------------------------------------------
# The entries (periods are numbered from 0; day d of a report is period d - 1)
# ---------------------------------------------------------------------------------------------------------
ENTRIES = [
    dict(
        slug="plant2111_capacity_loss", classes=["1.1"], cause_class="internal",
        report="A boiler failure at Plant 2111 cuts its output in half from day 8 to day 28.",
        window=(7, 27),
        details={"supplier_id": "PL2111", "impact_pct": 50, "applies_to": "all products of PL2111"},
        attributes=dict(scope="one_supplier", severity="partial_50", time_profile="window", timing="early_horizon",
                        sourcing_exposure="multi_sourced"),
        edits=both(
            offer_capacity=offer_cap_body('s == "PL2111" and 7 <= {T} <= 27', "cap * (1 - 50 / 100)",
                                          "boiler failure: every product of Plant 2111 loses 50% in periods 7-27"),
            supplier_capacity=supplier_cap_body('s == "PL2111" and 7 <= {T} <= 27', "cap * (1 - 50 / 100)",
                                                "boiler failure: Plant 2111's total loses 50% in periods 7-27")),
    ),
    dict(
        slug="plant2120_fire_outage", classes=["1.2"], cause_class="internal",
        report="A fire shuts Plant 2120 completely from day 30 to day 34.",
        window=(29, 33),
        details={"supplier_id": "PL2120", "impact_pct": 100, "applies_to": "all products of PL2120"},
        attributes=dict(scope="one_supplier", severity="total", time_profile="window", timing="mid_horizon",
                        sourcing_exposure="multi_sourced"),
        edits=both(
            offer_capacity=offer_cap_body('s == "PL2120" and 29 <= {T} <= 33', "0.0",
                                          "fire: Plant 2120 makes nothing in periods 29-33"),
            supplier_capacity=supplier_cap_body('s == "PL2120" and 29 <= {T} <= 33', "0.0",
                                                "fire: Plant 2120 makes nothing in periods 29-33")),
    ),
    dict(
        slug="plant2115_sos001l12p_line_stop", classes=["1.3"], cause_class="internal",
        report=("The filling line for SOS001L12P at Plant 2115 is down from day 20 to day 33 because of a broken "
                "mould; the plant's other products are not affected."),
        window=(19, 32),
        details={"supplier_id": "PL2115", "product_id": "SOS001L12P", "impact_pct": 100},
        attributes=dict(scope="one_offer", severity="total", time_profile="window", timing="mid_horizon",
                        sourcing_exposure="multi_sourced"),
        edits=both(
            offer_capacity=offer_cap_body('s == "PL2115" and p == "SOS001L12P" and 19 <= {T} <= 32', "0.0",
                                          "broken mould: Plant 2115 makes no SOS001L12P in periods 19-32")),
    ),
    dict(
        slug="plant2117_escalating_strike", classes=["1.4"], cause_class="internal",
        report=("A strike at Plant 2117 escalates: output falls by 25% from day 11, by 50% from day 18 and by 75% "
                "from day 25. The plant is back to normal on day 32."),
        window=(10, 30),
        details={"supplier_id": "PL2117", "steps": [{"periods": "10-16", "impact_pct": 25},
                                                    {"periods": "17-23", "impact_pct": 50},
                                                    {"periods": "24-30", "impact_pct": 75}]},
        attributes=dict(scope="one_supplier", severity="partial_75", time_profile="ramp", timing="early_horizon",
                        sourcing_exposure="multi_sourced"),
        edits=both(
            offer_capacity=ramp_body('net.offers[(s, p)]["capacity"]',
                                     "strike at Plant 2117: every product -25% in periods 10-16, -50% in 17-23, "
                                     "-75% in 24-30"),
            supplier_capacity=ramp_body('net.suppliers[s]["total_capacity"]',
                                        "strike at Plant 2117: total -25% in periods 10-16, -50% in 17-23, "
                                        "-75% in 24-30")),
    ),
    dict(
        slug="plant2103_monsoon_delay", classes=["3.1"], cause_class="natural",
        report=("Monsoon flooding on the roads around Plant 2103 adds 3 days to every delivery from the plant, "
                "for orders placed from day 8 to day 28."),
        window=(7, 27),
        details={"supplier_id": "PL2103", "delay_periods": 3, "lanes": "all lanes of PL2103"},
        attributes=dict(scope="one_supplier", severity="partial_50", time_profile="window", timing="early_horizon",
                        sourcing_exposure="multi_sourced"),
        edits=both(lead_time=lead_body('s == "PL2103" and 7 <= {T} <= 27', 3,
                                       "monsoon: orders placed at Plant 2103 in periods 7-27 take 3 more periods")),
    ),
    dict(
        slug="sl1130_dock_congestion", classes=["3.2"], cause_class="internal",
        report=("The receiving dock at storage location SL1130 is congested: every delivery to SL1130 ordered from "
                "day 22 to day 42 takes 2 extra days."),
        window=(21, 41),
        details={"warehouse_id": "SL1130", "delay_periods": 2, "lanes": "all lanes into SL1130 (25 plants)",
                 "note": "SupplyGraph has no ports; the shared node delaying several suppliers is SL1130's dock"},
        attributes=dict(scope="port_or_region", severity="partial_50", time_profile="window", timing="mid_horizon",
                        sourcing_exposure="multi_sourced"),
        edits=both(lead_time=lead_body('w == "SL1130" and 21 <= {T} <= 41', 2,
                                       "dock congestion: orders to SL1130 placed in periods 21-41 take 2 more periods")),
    ),
    dict(
        slug="plant2103_sl330_lane_closure", classes=["4.1"], cause_class="natural",
        report="Flood damage closes the bridge on the route from Plant 2103 to storage location SL330 from day 5 to day 19.",
        window=(4, 18),
        details={"supplier_id": "PL2103", "warehouse_id": "SL330", "lane": "PL2103 -> SL330"},
        attributes=dict(scope="one_lane", severity="total", time_profile="window", timing="early_horizon",
                        sourcing_exposure="multi_sourced"),
        edits=both(route_available=route_body('s == "PL2103" and w == "SL330" and 4 <= {T} <= 18',
                                              "bridge closed: no orders on Plant 2103 -> SL330 in periods 4-18")),
    ),
    dict(
        slug="plant_network_19xx_flood_closure", classes=["4.2"], cause_class="natural",
        report="Flooding closes every route out of the 19xx plant network (13 plants) from day 36 to day 41.",
        window=(35, 40),
        details={"region": "plant network 19xx", "suppliers": 13, "lanes": "every lane of every 19xx plant"},
        attributes=dict(scope="port_or_region", severity="total", time_profile="window", timing="late_horizon",
                        sourcing_exposure="multi_sourced"),
        edits=both(route_available=route_body(
            'net.suppliers[s]["region"] == "plant network 19xx" and 35 <= {T} <= 40',
            "flooding: no orders from any plant of the 19xx network in periods 35-40")),
    ),
    dict(
        slug="plant_network_21xx_energy_surcharge", classes=["5.1"], cause_class="market",
        report=("An energy surcharge raises the price of everything bought from the 21xx plant network by 25%, "
                "for orders placed from day 15 to day 42."),
        window=(14, 41),
        details={"region": "plant network 21xx", "impact_pct": 25, "applies_to": "unit price of every offer"},
        attributes=dict(scope="port_or_region", severity="partial_25", time_profile="window", timing="mid_horizon",
                        sourcing_exposure="multi_sourced"),
        edits=both(unit_price='''
price = net.offers[(s, p)]["price"]
# DISRUPTION EDIT: energy surcharge: +25% on everything bought from plant network 21xx, periods 14-41
if net.suppliers[s]["region"] == "plant network 21xx" and 14 <= {T} <= 41:
    return price * (1 + 25 / 100)
return price
'''),
    ),
    dict(
        slug="heatwave_s_group_demand_surge", classes=["6.1"], cause_class="natural",
        report="A heatwave raises demand for every S-group product by 50% at every storage location from day 10 to day 23.",
        window=(9, 22),
        details={"product_group": "S", "products": 14, "impact_pct": 50,
                 "sd_rule": "sd scaled by the same factor (coefficient of variation kept)"},
        attributes=dict(scope="network_wide", severity="partial_50", time_profile="window", timing="early_horizon",
                        sourcing_exposure="multi_sourced"),
        edits={
            "engine": {"demand_forecast": f'''
d = net.demand[(w, p)]
mean, sd = d["mean"], d["sd"]
# DISRUPTION EDIT: {HEAT}
if {HEAT_COND}:
    mean, sd = mean * (1 + 50 / 100), sd * (1 + 50 / 100)
return mean + net.params.get("planning_safety_factor", 0.0) * sd
'''},
            "world": {"demand_mean": f'''
mean = net.demand[(w, p)]["mean"]
# DISRUPTION EDIT: {HEAT}
if {HEAT_COND}:
    return mean * (1 + 50 / 100)
return mean
''', "demand_sd": f'''
sd = net.demand[(w, p)]["sd"]
# DISRUPTION EDIT: {HEAT}
if {HEAT_COND}:
    return sd * (1 + 50 / 100)
return sd
'''},
        },
    ),
    dict(
        slug="plant2103_audit_sourcing_cap", classes=["9.1"], cause_class="internal",
        report="After a quality audit, management caps orders from Plant 2103 at 1,000 units a day from day 15 to day 42.",
        window=(14, 41),
        details={"supplier_id": "PL2103", "max_units_per_period": 1000},
        expected_constraints=["For each period k in 14-41: total units ordered from PL2103 in k (all products and "
                              "storage locations) <= 1000."],
        attributes=dict(scope="one_supplier", severity="partial_50", time_profile="window", timing="mid_horizon",
                        sourcing_exposure="multi_sourced"),
        edits={"engine": {"extra_constraints": '''
# DISRUPTION EDIT: quality audit: orders from Plant 2103 capped at 1,000 units per period in periods 14-41
for k in K:
    if 14 <= k <= 41:
        vs = [v for (s, p, w, kk), v in x.items() if s == "PL2103" and kk == k]
        if vs:
            h.addConstr(sum(vs) <= 1000, name=f"pl2103_cap[{k}]")
'''}},
    ),
    dict(
        slug="dual_sourcing_mandate", classes=["9.2"], cause_class="internal",
        report="From day 8 on, no plant may supply more than half of any product's orders on any day.",
        window=(7, 55),
        details={"max_share_per_plant": 0.5, "applies_to": "every product, every period from 7"},
        expected_constraints=["For each product p, plant s and period k >= 7: units of p ordered from s in k <= 0.5 x "
                              "units of p ordered from all plants in k. A single-sourced product can then not be "
                              "ordered at all."],
        attributes=dict(scope="network_wide", severity="partial_50", time_profile="permanent", timing="early_horizon",
                        sourcing_exposure="multi_sourced"),
        edits={"engine": {"extra_constraints": '''
# DISRUPTION EDIT: dual sourcing: from period 7, no plant supplies more than 50% of a product's orders in a period
by_product, by_plant = {}, {}
for (s, p, w, kk), v in x.items():
    if kk >= 7:
        by_product.setdefault((p, kk), []).append(v)
        by_plant.setdefault((s, p, kk), []).append(v)
total = {key: sum(vs) for key, vs in by_product.items()}
for (s, p, kk), vs in by_plant.items():
    h.addConstr(sum(vs) - 0.5 * total[(p, kk)] <= 0, name=f"dual_source[{s},{p},{kk}]")
'''}},
    ),
    dict(
        slug="daily_purchasing_budget", classes=["9.3"], cause_class="internal",
        report=("Because of a cash shortage, purchasing (price plus transport) is capped at 85,000 a day for orders "
                "placed from day 22 to day 42."),
        window=(21, 41),
        details={"budget_per_period": 85000, "counts": "unit price + transport cost of every unit ordered",
                 "reference": "nominal purchasing averages about 106,000 a day"},
        expected_constraints=["For each period k in 21-41: sum over orders placed in k of (unit price + transport "
                              "cost) x units <= 85000."],
        attributes=dict(scope="network_wide", severity="partial_25", time_profile="window", timing="mid_horizon",
                        sourcing_exposure="multi_sourced"),
        edits={"engine": {"extra_constraints": '''
# DISRUPTION EDIT: cash shortage: purchases (price + transport) of orders placed in each period 21-41 <= 85,000
for k in K:
    if 21 <= k <= 41:
        terms = [(unit_price(net, s, p, kk) + transport_cost(net, s, w, kk)) * v
                 for (s, p, w, kk), v in x.items() if kk == k]
        if terms:
            h.addConstr(sum(terms) <= 85000, name=f"budget[{k}]")
'''}},
    ),
    dict(
        slug="emergency_supplier_pl9001", classes=["10.1"], cause_class="market",
        report=("We signed an emergency contract with a new manufacturer, PL9001, that can supply up to 1,500 units a "
                "day of SOS001L12P from day 10 until the end of the horizon, at 3.50 a unit, with 3-day deliveries "
                "to every storage location at 0.10 a unit."),
        window=(9, 55),
        details={"new_supplier": "PL9001", "product_id": "SOS001L12P", "capacity_per_period": 1500,
                 "unit_price": 3.5, "lead_time_periods": 3, "transport_cost_per_unit": 0.1,
                 "lanes": "to all 13 storage locations"},
        attributes=dict(scope="one_supplier", severity="total", time_profile="window", timing="early_horizon",
                        sourcing_exposure="multi_sourced"),
        data=add_rows({
            "suppliers.csv": ["PL9001,Contract manufacturer 9001,Bangladesh,contract manufacturer,1500"],
            "supplier_products.csv": ["PL9001,SOS001L12P,3.5,1500"],
            "lanes.csv": [f"PL9001,{w},3,0.1,emergency contract" for w in WAREHOUSES],
        }),
        edits=both(
            offer_capacity=offer_cap_body('s == "PL9001" and {T} < 9', "0.0",
                                          "emergency manufacturer PL9001 (new rows in data/) supplies only from period 9"),
            supplier_capacity=supplier_cap_body('s == "PL9001" and {T} < 9', "0.0",
                                                "emergency manufacturer PL9001 supplies only from period 9")),
    ),
    dict(
        slug="plant1903_qualified_for_sos001l12p", classes=["10.3"], cause_class="internal",
        report=("Plant 1903 has been qualified to make SOS001L12P: up to 600 units a day, on top of its current "
                "output, from day 15 until the end of the horizon, at 3.10 a unit, using its existing routes."),
        window=(14, 55),
        details={"supplier_id": "PL1903", "product_id": "SOS001L12P", "capacity_per_period": 600, "unit_price": 3.1,
                 "supplier_total": "raised by 600 from period 14 (the new line adds output)"},
        attributes=dict(scope="one_offer", severity="total", time_profile="window", timing="mid_horizon",
                        sourcing_exposure="multi_sourced"),
        data=add_rows({"supplier_products.csv": ["PL1903,SOS001L12P,3.1,600"]}),
        edits=both(
            offer_capacity=offer_cap_body('s == "PL1903" and p == "SOS001L12P" and {T} < 14', "0.0",
                                          "Plant 1903's new SOS001L12P line (new row in data/) runs only from period 14"),
            supplier_capacity=supplier_cap_body('s == "PL1903" and {T} >= 14', "cap + 600",
                                                "Plant 1903's total rises by the new line's 600 from period 14")),
    ),
]


# ---------------------------------------------------------------------------------------------------------
# Writing the model files
# ---------------------------------------------------------------------------------------------------------
def replace_body(src: str, fname: str, body: str) -> str:
    """Replace the body of top-level function `fname` (after its docstring) with `body`."""
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == fname)
    lines = src.splitlines(keepends=True)
    first = fn.body[0]
    has_doc = isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant) \
        and isinstance(first.value.value, str)
    start = first.end_lineno if has_doc else first.lineno - 1
    new = textwrap.indent(textwrap.dedent(body).strip("\n") + "\n", "    ")
    return "".join(lines[:start]) + new + "".join(lines[fn.end_lineno:])


def write_model(e: dict, folder: Path) -> None:
    model = folder / "model"
    model.mkdir(parents=True)
    for key, base, T in (("engine", models.BASE_ENGINE, "k"), ("world", models.BASE_WORLD, "t")):
        src = base.read_text()
        for fname, body in e["edits"].get(key, {}).items():
            src = replace_body(src, fname, body.replace("{T}", T))
        (model / base.name).write_text(src)
    if e.get("data"):
        e["data"](model / "data")
    (model / "template.json").write_text(json.dumps(e["template"], indent=2) + "\n")


def dataset_hash(folder: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(folder.glob("*.csv")) + [folder / "params.json"]:
        h.update(f.name.encode() + b"\0" + f.read_bytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------
# Work done in worker processes
# ---------------------------------------------------------------------------------------------------------
def task_check(scenario: str) -> dict:
    from twin.check import check
    return check(DATASET, scenario, test_run=True)


def task_sim(scenario: str, seed: int) -> dict:
    """One seed: the twin's three scenarios with common random numbers (twin.scenarios._one_run)."""
    from twin.scenarios import _one_run
    from twin.schema import load_dataset
    base = load_dataset(DATASET)
    sc = models.load_scenario(scenario)
    real = load_dataset(sc.data) if sc.data else base
    _, out = _one_run((0, seed, base, sc, real))     # run number 0 -> the demand seed is exactly `seed`
    keep = {}
    for name, o in out.items():
        keep[name] = {"cost": o["overall_cost"], "fill_rate": o["fill_rate"], "lost_units": o["lost_units"],
                      "products_stocked_out": sum(1 for v in o["lost_by_product"].values() if v > 1e-6),
                      "refused_units": o["refused_units"],
                      "lost": list(o["trace"]["lost"]), "demand": list(o["trace"]["demand"])}
    return keep


def task_lp(engine: str, data: str | None, fix_until: int, fixed: dict | None) -> dict:
    """LP reference: one solve of the engine over the whole horizon from period 0 on the planner's forecast.

    Order variables of periods < fix_until are fixed to `fixed` (the baseline plan); the rest are free.
      baseline    base engine, fix_until 0
      recovery    scenario engine, fix_until = known_from_period (the plan before the disruption is kept)
      do_nothing  scenario engine, fix_until = horizon (the whole baseline plan is kept)
    """
    import importlib.util
    from twin.schema import load_dataset
    net = load_dataset(data or DATASET)
    H = net.params["horizon_periods"]
    net.params["lookahead_periods"] = H
    spec = importlib.util.spec_from_file_location(f"lpref_{abs(hash((engine, fix_until)))}", engine)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    state = {}
    original = mod.extra_constraints

    def with_fixing(h, x, I, u, net_, K):
        original(h, x, I, u, net_, K)
        state.update(h=h, x=x, u=u, K=K)
        if fix_until > 0:
            for key, v in x.items():
                if key[3] < fix_until:
                    val = fixed.get(key, 0.0)
                    h.changeColBounds(v.index, val, val)
            state["missing"] = [k for k, val in fixed.items() if k[3] < fix_until and val > 1e-6 and k not in x]

    mod.extra_constraints = with_fixing
    inventory = {k: float(v) for k, v in net.initial_inventory.items()}
    forecast = sum(mod.demand_forecast(net, w, p, k) for (w, p) in net.demand_pairs() for k in range(H))
    try:
        res = mod.solve_window(net, 0, inventory, {})
    except mod.InfeasibleModel as e:
        return {"objective": None, "fill_rate": None, "lost_units": None, "feasible": False,
                "reason": str(e)[:500]}
    if state.get("missing"):
        return {"objective": None, "fill_rate": None, "lost_units": None, "feasible": False,
                "reason": f"{len(state['missing'])} baseline orders use routes the disrupted model does not allow"}
    vals = state["h"].getSolution().col_value
    lost = float(sum(vals[v.index] for v in state["u"].values()))
    out = {"objective": round(res["objective"], 4), "fill_rate": round(1 - lost / forecast, 6),
           "lost_units": round(lost, 4), "feasible": True}
    if fix_until == 0:
        out["_plan"] = {key: float(vals[v.index]) for key, v in state["x"].items() if vals[v.index] > 1e-9}
    return out


# ---------------------------------------------------------------------------------------------------------
# Metrics and labels
# ---------------------------------------------------------------------------------------------------------
def seed_metrics(mode: dict, nominal: dict, start: int) -> dict:
    fill = [1 - l / d if d else 1.0 for l, d in zip(mode["lost"], mode["demand"])]
    base = [1 - l / d if d else 1.0 for l, d in zip(nominal["lost"], nominal["demand"])]
    below = [t for t in range(len(fill)) if fill[t] < base[t] - FILL_TOL]
    after = [t for t in below if t >= start]
    if not after:
        ttr = 0
    elif after[-1] == len(fill) - 1:
        ttr = None                      # still below baseline in the last period
    else:
        ttr = after[-1] + 1 - start
    return {"cost": round(mode["cost"], 4), "fill_rate": round(mode["fill_rate"], 6),
            "lost_units": round(mode["lost_units"], 4), "products_stocked_out": mode["products_stocked_out"],
            "days_below_baseline_fill": len(below),
            "resilience_loss_area": round(sum(max(0.0, b - f) for b, f in zip(base, fill)), 6),
            "time_to_recover": ttr}


def summary(per_seed: list[dict]) -> dict:
    out = {}
    for f in SPEC_FIELDS:
        vals = [r[f] for r in per_seed if r[f] is not None]
        s = {"mean": None, "std": None, "p05": None, "p95": None}
        if vals:
            a = np.array(vals, dtype=float)
            s = {"mean": round(float(a.mean()), 6), "std": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 6),
                 "p05": round(float(np.percentile(a, 5)), 6), "p95": round(float(np.percentile(a, 95)), 6)}
        if f == "time_to_recover":
            s["runs_not_recovered"] = sum(1 for r in per_seed if r[f] is None)
        out[f] = s
    return out


def outcome(sim: dict) -> tuple[str, str]:
    """disruption_types.yaml outcome_classes, on the simulation means (fill rate, cost as the objective)."""
    m = {k: sim[k]["summary"] for k in MODES}
    fb, fd, fr = (m[k]["fill_rate"]["mean"] for k in MODES)
    cb, cd, cr = (m[k]["cost"]["mean"] for k in MODES)
    lost_r = m["recovery"]["lost_units"]["mean"]
    if abs(cd - cb) <= 0.001 * cb:
        return "no_recovery_needed", "do-nothing cost within 0.1% of baseline"
    if abs(cr - cd) <= 0.001 * cd and lost_r > 0:
        return "unrecoverable", "recovery cost within 0.1% of do nothing, with lost demand"
    dn_worse = fd < fr or cd > cr * 1.001
    if fr >= fb - 0.005 and dn_worse:
        return "fully_recoverable", "recovery fill within 0.5 points of baseline and do nothing worse (fill or cost)"
    if fd < fr < fb - 0.005:
        return "partly_recoverable", "recovery fill above do nothing but more than 0.5 points below baseline"
    return "unclassified", "no outcome rule applies (recovery is not better than do nothing)"


# ---------------------------------------------------------------------------------------------------------
def build() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    from twin.schema import load_dataset
    H = load_dataset(DATASET).params["horizon_periods"]
    before = {"optimization_engine": models.file_hash(models.BASE_ENGINE),
              "world": models.file_hash(models.BASE_WORLD), "data": dataset_hash(DATASET)}

    # 1. folders and model files
    for i, e in enumerate(ENTRIES, 1):
        e["id"] = f"{INSTANCE}-{i:04d}"
        e["folder"] = OUT / f"{e['id']}_{e['slug']}"
        a, b = e["window"]
        e["template"] = {"disruption_name": e["slug"].replace("_", " "), "description": e["report"],
                         "start_period": a, "end_period": b, "known_from_period": a, "details": e["details"]}
        write_model(e, e["folder"])

    # 2. checks, LP references and the 10-seed simulations, in parallel
    workers = max(1, (os.cpu_count() or 2) - 1)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        base_lp = ex.submit(task_lp, str(models.BASE_ENGINE), None, 0, None)
        checks = {e["id"]: ex.submit(task_check, str(e["folder"] / "model")) for e in ENTRIES}
        sims = {(e["id"], s): ex.submit(task_sim, str(e["folder"] / "model"), s) for e in ENTRIES for s in SEEDS}
        base_lp = base_lp.result()
        plan = base_lp.pop("_plan")
        lps = {}
        for e in ENTRIES:
            model = e["folder"] / "model"
            data = str(model / "data") if (model / "data").exists() else None
            eng = str(model / "optimization_engine.py")
            lps[e["id"]] = {"do_nothing": ex.submit(task_lp, eng, data, H, plan),
                            "recovery": ex.submit(task_lp, eng, data, e["window"][0], plan)}
        checks = {k: f.result() for k, f in checks.items()}
        sims = {k: f.result() for k, f in sims.items()}
        lps = {k: {m: f.result() for m, f in v.items()} for k, v in lps.items()}

    # 3. entry files
    index = []
    for e in ENTRIES:
        folder, model, rep = e["folder"], e["folder"] / "model", checks[e["id"]]
        (folder / "check_report.json").write_text(json.dumps(rep, indent=2, default=str) + "\n")
        from twin.check import _line, parameter_changes
        base = load_dataset(DATASET)
        sc = models.load_scenario(model)
        real = load_dataset(sc.data) if sc.data else base
        ch = parameter_changes(base, sc, real)
        simulation, traces = {"seeds": SEEDS}, {"seeds": SEEDS}
        for spec_name, twin_name in MODES.items():
            per_seed = []
            for s in SEEDS:
                run = sims[(e["id"], s)]
                per_seed.append({"seed": s, **seed_metrics(run[twin_name], run["nominal"], e["window"][0])})
            simulation[spec_name] = {"per_seed": per_seed, "summary": summary(per_seed)}
            traces[spec_name] = {str(s): {"demand": [round(v, 4) for v in sims[(e["id"], s)][twin_name]["demand"]],
                                          "lost": [round(v, 4) for v in sims[(e["id"], s)][twin_name]["lost"]]}
                                 for s in SEEDS}
        oc, why = outcome(simulation)
        after = {"optimization_engine": models.file_hash(sc.engine), "world": models.file_hash(sc.world),
                 "data": dataset_hash(sc.data) if sc.data else before["data"]}
        entry = {
            "id": e["id"], "instance": INSTANCE, "report_text": e["report"], "cause_class": e["cause_class"],
            "classes": e["classes"],
            "attributes": {**e["attributes"],
                           "duration_vs_stock": ("absorbed_by_starting_stock" if e["window"][1] - e["window"][0] + 1 <= 7
                                                 else "exceeds_starting_stock"),
                           "notice": "immediate", "composition": "single"},
            "template": e["template"],
            "expected_changes": {
                "changed_functions": ch["changed_functions"],
                "planner_parameters": [_line(r) for r in ch["_rows"]["planner"]],
                "world_parameters": [_line(r) for r in ch["_rows"]["world"]],
            },
            **({"expected_constraints": e["expected_constraints"]} if e.get("expected_constraints") else {}),
            "model_files": {"optimization_engine": "model/optimization_engine.py", "world": "model/world.py",
                            "template": "model/template.json",
                            "data": "model/data/" if sc.data else None},
            "model_version_before": before, "model_version_after": after,
            "check_ok": rep["ok"], "check_warnings": rep.get("warnings", []),
            "outcome_class": oc, "outcome_reason": why,
            "lp_reference": {"baseline": base_lp, **lps[e["id"]]},
            "simulation": simulation,
        }
        (folder / "entry.json").write_text(json.dumps(entry, indent=2) + "\n")
        (folder / "simulation_traces.json").write_text(json.dumps(traces) + "\n")
        m = simulation
        index.append({"id": e["id"], "folder": f"{INSTANCE}/{folder.name}", "classes": e["classes"],
                      "cause_class": e["cause_class"], "window": list(e["window"]), "check_ok": rep["ok"],
                      "outcome_class": oc,
                      "fill_rate_mean": {k: m[k]["summary"]["fill_rate"]["mean"] for k in MODES},
                      "cost_mean": {k: m[k]["summary"]["cost"]["mean"] for k in MODES}})
        print(f"{e['id']} {e['classes']} check_ok={rep['ok']} outcome={oc} "
              f"fill b/dn/r={[round(m[k]['summary']['fill_rate']['mean'], 4) for k in MODES]}", flush=True)
    (ROOT / f"index_{INSTANCE}.json").write_text(json.dumps({"instance": INSTANCE, "seeds": SEEDS,
                                                             "entries": index}, indent=2) + "\n")


if __name__ == "__main__":
    build()
