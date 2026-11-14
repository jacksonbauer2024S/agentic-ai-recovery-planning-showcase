"""Tests for the digital twin. Run from digital_twin/:  python -m pytest -q tests

HOW TO READ THIS FILE
  Each test function checks one behavior and fails loudly if it breaks. Sections:
    data          the datasets load and the checks in schema.validate catch bad data
    optimization  the base LP respects capacities
    scenarios     the demonstration scenarios; repeatable results
    any shape     disruptions of very different shapes, written the way the modeler agent writes them
                  (edited copies of optimization_engine.py and world.py), run through check and run
    bad edits     the check catches edits that cannot be used, and explains an infeasible model
  Most tests use the small dataset because it is fast and easy to check by hand.

Helper `scenario()` builds a scenario folder in a temporary directory: it copies the base model files and
replaces whole functions by name (`edit_function`), exactly like an agent editing the file would.
"""
import ast
import csv
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]      # the digital_twin/ folder
sys.path.insert(0, str(ROOT))                   # so "import twin" works when pytest runs from anywhere

from twin import models  # noqa: E402
from twin.check import check  # noqa: E402
from twin.optimization_engine import solve_window  # noqa: E402
from twin.scenarios import run  # noqa: E402
from twin.schema import load_dataset, validate  # noqa: E402
from twin.world import confirm_orders  # noqa: E402

SMALL, MEDIUM = ROOT / "datasets/small", ROOT / "datasets/medium-supplygraph"
DEMOS = ROOT / "scenarios"


@pytest.fixture(scope="module")
def small():
    """The small dataset, loaded once and shared by the tests that ask for `small`."""
    return load_dataset(SMALL)


def edit_function(src: str, name: str, new_code: str) -> str:
    """Replace the top-level function `name` in a file's source with new_code (a complete def)."""
    tree = ast.parse(src)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    lines = src.splitlines(keepends=True)
    return "".join(lines[:node.lineno - 1]) + new_code.strip("\n") + "\n" + "".join(lines[node.end_lineno:])


def scenario(tmp_path, template: dict, engine: dict = None, world: dict = None, data=None) -> Path:
    """A scenario folder: template + base files with the given functions replaced (+ optional data copy)."""
    folder = tmp_path / template["disruption_name"].replace(" ", "_")
    folder.mkdir()
    (folder / "template.json").write_text(json.dumps(template))
    for fname, base, edits in (("optimization_engine.py", models.BASE_ENGINE, engine or {}),
                               ("world.py", models.BASE_WORLD, world or {})):
        src = base.read_text()
        for fn, code in edits.items():
            src = edit_function(src, fn, code)
        (folder / fname).write_text(src)
    if data:
        shutil.copytree(SMALL, folder / "data")
        data(folder / "data")
    return folder


def T(name, a, b, **kw):
    return {"disruption_name": name, "description": name, "start_period": a, "end_period": b, **kw}


# ---- data
@pytest.mark.parametrize("path, size", [(SMALL, (2, 3, 2)), (MEDIUM, (40, 25, 13)),
                                        (ROOT / "datasets/medium-brunel", (20, 19, 10))])
def test_datasets_load(path, size):
    """All datasets load in the same format; only the sizes (products, suppliers, warehouses) differ."""
    net = load_dataset(path)
    assert (len(net.products), len(net.suppliers), len(net.warehouses)) == size


def test_validation_catches_short_lookahead(small):
    """A lookahead not longer than the longest lead time must be rejected."""
    bad = small.copy()
    bad.params["lookahead_periods"] = 2      # longest lead time is 3
    with pytest.raises(ValueError, match="lookahead"):
        validate(bad)


def test_validation_catches_unknown_supplier(small):
    """An offer from a supplier that does not exist must be rejected."""
    bad = small.copy()
    bad.offers[("S9", "P1")] = {"price": 1.0, "capacity": 1.0}
    with pytest.raises(ValueError, match="unknown supplier"):
        validate(bad)


# ---- optimization (base model)
def test_lp_orders_nothing_when_stock_covers_window(small):
    """With far more stock than the window needs, buying anything would only add cost."""
    inv = {wp: 10_000 for wp in small.demand_pairs()}
    assert solve_window(small, 0, inv, {})["orders"] == {}


def test_lp_respects_capacities(small):
    """With demand far above capacity, orders never exceed the product and shared supplier caps."""
    big = small.copy()
    for d in big.demand.values():
        d["mean"] *= 3
    orders = solve_window(big, 0, {}, {})["orders"]
    by_offer, by_supp = {}, {}
    for (s, p, w), q in orders.items():
        by_offer[(s, p)] = by_offer.get((s, p), 0) + q
        by_supp[s] = by_supp.get(s, 0) + q
    for (s, p), q in by_offer.items():
        assert q <= small.offers[(s, p)]["capacity"] + 1e-6
    assert by_supp["S1"] <= 80 + 1e-6 and by_supp["S3"] <= 70 + 1e-6   # shared supplier caps


def test_base_world_confirms_at_most_capacity(small):
    """Orders above a real limit are scaled down to it; orders within the limits are all confirmed."""
    orders = {("S1", "P1", "W1"): 70, ("S1", "P2", "W1"): 30}           # S1/P1 cap 60, S1 shared cap 80
    ok, refused = confirm_orders(small, 0, orders)
    assert ok[("S1", "P1", "W1")] <= 60 + 1e-6 and sum(ok.values()) <= 80 + 1e-6
    assert refused == pytest.approx(100 - sum(ok.values()))
    assert confirm_orders(small, 0, {("S1", "P1", "W1"): 50, ("S1", "P2", "W1"): 30})[1] == 0


# ---- demonstration scenarios
@pytest.mark.parametrize("folder", sorted(p for p in DEMOS.glob("small/*") if p.is_dir()))
def test_demo_scenarios_pass_check(folder):
    rep = check(SMALL, folder, test_run=False)
    assert rep["ok"], rep["errors"]
    assert rep["changes"]["belief_vs_truth"] == []          # the informed planner believes the truth


def test_demo_check_reports_exact_change():
    """Taiwan -50% periods 3-8: the check states it in plain terms, for the planner and the world."""
    ch = check(SMALL, DEMOS / "small/taiwan_capacity_loss", test_run=False)["changes"]
    assert ch["world_parameters"] == ["offer_capacity[S2,P1] periods 3-8: 80 -> 40"]
    assert ch["planner_parameters"] == ch["world_parameters"]


def test_recovery_beats_do_nothing_small():
    """End to end: re-planning after the Taiwan loss serves more demand than doing nothing."""
    sc = run(SMALL, DEMOS / "small/taiwan_capacity_loss", runs=5, workers=1)["scenarios"]
    assert sc["recovery"]["fill_rate_mean"] > sc["do_nothing"]["fill_rate_mean"]
    assert sc["recovery"]["lost_demand_units_mean"] < sc["do_nothing"]["lost_demand_units_mean"]


def test_repeatable_and_independent_of_workers():
    """Same inputs -> identical results, whether runs are done one by one or in 3 parallel workers."""
    f = DEMOS / "small/vietnam_capacity_loss"
    a, b, c = run(SMALL, f, runs=4, workers=1), run(SMALL, f, runs=4, workers=1), run(SMALL, f, runs=4, workers=3)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True) == json.dumps(c, sort_keys=True)


# ---- disruptions of any shape (none of these exists in the twin's code)
SURGE_DELAY = {
    "demand_mean": '''
def demand_mean(net, w, p, t):
    m = net.demand[(w, p)]["mean"]
    return m * 1.5 if p == "P1" and 4 <= t <= 7 else m''',
    "lead_time": '''
def lead_time(net, s, w, t):
    L = net.lanes[(s, w)]["lead"]
    return L + 2 if s == "S2" and 3 <= t <= 6 else L'''}
SURGE_DELAY_ENGINE = {
    "demand_forecast": '''
def demand_forecast(net, w, p, k):
    d = net.demand[(w, p)]
    m = d["mean"] * 1.5 if p == "P1" and 4 <= k <= 7 else d["mean"]
    return m + net.params.get("planning_safety_factor", 0.0) * d["sd"]''',
    "lead_time": SURGE_DELAY["lead_time"].replace("(net, s, w, t)", "(net, s, w, k)").replace("<= t <=", "<= k <=")}


def test_combined_demand_surge_and_shipping_delay(tmp_path):
    """Demand for P1 +50% in periods 4-7 and Taiwan shipments 2 periods slower in 3-6, at once."""
    f = scenario(tmp_path, T("surge and delay", 3, 7), SURGE_DELAY_ENGINE, SURGE_DELAY)
    rep = check(SMALL, f)
    assert rep["ok"], rep["errors"]
    lines = rep["changes"]["world_parameters"]
    assert any(ln.startswith("demand_mean[W1,P1] periods 4-7") for ln in lines)
    assert any(ln.startswith("lead_time[S2,W1] periods 3-6") for ln in lines)
    sc = run(SMALL, f, runs=5, workers=1)["scenarios"]
    assert sc["do_nothing"]["demand_units_mean"] > sc["nominal"]["demand_units_mean"]   # the surge is real
    assert sc["recovery"]["lost_demand_units_mean"] < sc["do_nothing"]["lost_demand_units_mean"]


def test_lane_closure(tmp_path):
    """S2 cannot deliver to W1 in periods 2-5: the replayed plan is refused there, the informed planner reroutes."""
    world = {"route_open": '''
def route_open(net, s, p, w, t):
    return not (s == "S2" and w == "W1" and 2 <= t <= 5)'''}
    engine = {"route_available": world["route_open"].replace("route_open", "route_available").replace(", t)", ", k)")
              .replace("<= t <=", "<= k <=")}
    f = scenario(tmp_path, T("lane closure", 2, 5), engine, world)
    assert check(SMALL, f)["ok"]
    sc = run(SMALL, f, runs=3, workers=1)["scenarios"]
    assert sc["do_nothing"]["refused_units_mean"] > 0 and sc["recovery"]["refused_units_mean"] == 0


def test_warehouse_fire_event(tmp_path):
    """A one-off event in the world only: all of W1's P1 stock burns at the start of period 5."""
    world = {"extra_processes": '''
def extra_processes(ctx):
    env, L = ctx["env"], ctx["L"]
    def fire():
        yield env.timeout(5 * L - env.now)
        node = ctx["nodes"]["W1:P1"]
        if node.inventory.level > 0:
            node.inventory.destroy(node.inventory.level, reason="fire")
    env.process(fire())'''}
    f = scenario(tmp_path, T("warehouse fire", 5, 5), None, world)
    rep = check(SMALL, f)
    assert rep["ok"] and any("optimization_engine.py is unchanged" in w for w in rep["warnings"])
    sc = run(SMALL, f, runs=3, workers=1)["scenarios"]
    assert sc["do_nothing"]["lost_demand_units_mean"] > sc["nominal"]["lost_demand_units_mean"]


def test_emergency_supplier_from_data_copy(tmp_path):
    """Taiwan shuts down (periods 3-8) and an emergency supplier S4 is added in the scenario's data."""
    def add_s4(d):
        def append(name, row):
            with open(d / name, "a", newline="") as fh:
                csv.writer(fh, lineterminator="\n").writerow(row)
        append("suppliers.csv", ["S4", "Emergency", "USA", "North America", ""])
        append("supplier_products.csv", ["S4", "P1", 12, 60])   # between S1 (11) and S3 (13)
        append("lanes.csv", ["S4", "W1", 1, 0.5])
        append("lanes.csv", ["S4", "W2", 1, 0.5])
    shut = '''
def offer_capacity(net, s, p, t):
    cap = net.offers[(s, p)]["capacity"]
    return 0.0 if s == "S2" and 3 <= t <= 8 else cap'''
    f = scenario(tmp_path, T("emergency supplier", 3, 8), {"offer_capacity": shut.replace(", t)", ", k)")
                                                           .replace("<= t <=", "<= k <=")},
                 {"offer_capacity": shut}, data=add_s4)
    rep = check(SMALL, f)
    assert rep["ok"], rep["errors"]
    assert any(ln.startswith("offer_capacity[S4,P1]") and "absent -> 60" in ln
               for ln in rep["changes"]["world_parameters"])
    sc = run(SMALL, f, runs=3, workers=1)["scenarios"]
    assert sc["recovery"]["units_received_by_supplier"].get("S4", 0) > 0
    assert sc["do_nothing"]["units_received_by_supplier"].get("S4", 0) == 0   # the old plan never uses it


def test_extra_constraint_in_planner(tmp_path):
    """A rule that is not a parameter: at most 20 units per period from S2 (planner only)."""
    engine = {"extra_constraints": '''
def extra_constraints(h, x, I, u, net, K):
    for k in K:
        vs = [v for (s, p, w, kk), v in x.items() if s == "S2" and kk == k]
        if vs:
            h.addConstr(sum(vs) <= 20, name=f"s2_limit[{k}]")'''}
    f = scenario(tmp_path, T("S2 limit", 0, 11), engine, None)
    rep = check(SMALL, f)
    assert rep["ok"] and "changed extra_constraints" in rep["changes"]["changed_functions"]["optimization_engine.py"]
    orders = run(SMALL, f, runs=1, workers=1)["orders_first_run"]["recovery"]
    assert max(q for k, q in orders.items() if k.startswith("S2|")) <= 20 + 1e-6


def test_late_discovery(tmp_path):
    """The planner learns of the Taiwan loss two periods late: until then even 'recovery' orders are refused."""
    src = DEMOS / "small/taiwan_capacity_loss"
    f = tmp_path / "late"
    shutil.copytree(src, f)
    t = json.loads((f / "template.json").read_text())
    (f / "template.json").write_text(json.dumps({**t, "known_from_period": 5}))
    rep = check(SMALL, f, test_run=False)
    assert rep["ok"] and any("before the planner knows" in w for w in rep["warnings"])
    per = run(SMALL, f, runs=2, workers=1)["scenarios"]["recovery"]["per_period_mean"]["refused"]
    assert per[3] > 0 and per[5] == 0


def test_belief_differs_from_truth_is_reported(tmp_path):
    """The world loses 50% but the planner was told 30%: the check lists the mismatch for the skeptic."""
    code = '''
def offer_capacity(net, s, p, t):
    cap = net.offers[(s, p)]["capacity"]
    return cap * {f} if s == "S2" and 3 <= t <= 8 else cap'''
    f = scenario(tmp_path, T("mismatch", 3, 8),
                 {"offer_capacity": code.format(f=0.7).replace(", t)", ", k)").replace("<= t <=", "<= k <=")},
                 {"offer_capacity": code.format(f=0.5)})
    rep = check(SMALL, f, test_run=False)
    assert rep["changes"]["belief_vs_truth"] == ["offer_capacity (world: offer_capacity)[S2,P1] periods 3-8: 40 -> 56"]
    assert any("belief differs" in w for w in rep["warnings"])


# ---- bad edits are caught before the skeptic sees them
@pytest.mark.parametrize("engine, world, msg", [
    ({"lead_time": "def lead_time(net, s, w, k):\n    return 0"}, None, "whole number >= 1"),
    ({"unit_price": "def unit_price(net, s, p, k):\n    return net.offers[(s, p)]['cost']"}, None, "KeyError"),
    ({"offer_capacity": "def offer_capacity(net, s, p):\n    return None"}, None, "must keep the parameters"),
    (None, {"demand_mean": "def demand_mean(net, w, p, t):\n    return -1.0"}, "negative"),
    (None, {"route_open": "def route_open(net, s, p, w, t)\n    return True"}, "does not compile"),
])
def test_unusable_edits_are_errors(tmp_path, engine, world, msg):
    rep = check(SMALL, scenario(tmp_path, T("bad", 2, 4), engine, world))
    assert not rep["ok"] and any(msg in e for e in rep["errors"]), rep["errors"]


def test_unchanged_scenario_and_bad_template_are_errors(tmp_path):
    rep = check(SMALL, scenario(tmp_path, T("nothing", 2, 40)))
    assert not rep["ok"]
    assert any("outside periods" in e for e in rep["errors"]) and any("changes nothing" in e for e in rep["errors"])


def test_infeasible_edit_is_explained_not_relaxed(tmp_path):
    """An impossible rule (buy 10,000 units from S1 every period) makes the LP infeasible: the check fails and
    names the conflicting constraints."""
    engine = {"extra_constraints": '''
def extra_constraints(h, x, I, u, net, K):
    vs = [v for (s, p, w, k), v in x.items() if s == "S1" and k == K[0]]
    h.addConstr(sum(vs) >= 10000, name="impossible_minimum")'''}
    rep = check(SMALL, scenario(tmp_path, T("impossible", 2, 4), engine, None))
    assert not rep["ok"] and any("InfeasibleModel" in e for e in rep["errors"])
    assert "impossible_minimum" in rep["test_run"]["conflicting_constraints"]
