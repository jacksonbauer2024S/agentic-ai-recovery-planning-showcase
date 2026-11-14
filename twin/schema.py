"""Canonical data model of the digital twin, its loader and its checks.

HOW TO READ THIS FILE
  1. `Network` is the one object that holds a whole dataset in memory. Every other module
     (optimization, world, simulation, scenarios) receives a Network and nothing else.
  2. `load_dataset()` reads the CSV files of one dataset folder into a Network.
  3. `validate()` checks the Network and stops with a clear error list if anything is wrong.

Every dataset (levels small, medium, hard; e.g. small, medium-supplygraph, medium-brunel) is stored in the same CSV format:

  products.csv           product_id, name, unit, holding_cost_per_period, lost_sale_penalty, group
  suppliers.csv          supplier_id, name, country, region, total_capacity_per_period (blank = none)
  supplier_products.csv  supplier_id, product_id, unit_price, capacity_per_period (blank = none)
  warehouses.csv         warehouse_id, name, region, capacity (blank = none)
  lanes.csv              supplier_id, warehouse_id, lead_time_periods, transport_cost_per_unit
  demand.csv             warehouse_id, product_id, mean_per_period, sd_per_period
  initial_inventory.csv  warehouse_id, product_id, quantity
  params.json            period_length_days, horizon_periods, lookahead_periods, ... (see README)

Vocabulary used throughout the code:
  s = supplier id, p = product id, w = warehouse id, t or k = period number (starting at 0)
  offer = (s, p): supplier s can provide product p, at a price and (optionally) a capacity
  lane  = (s, w): supplier s can ship to warehouse w, with a lead time and a transport cost
  route = (s, p, w): an offer + a lane + demand for p at w, i.e. a path product can actually flow on

Demand is random: each period, product p draws one standard-normal shock z[p, t] shared by all
warehouses, and warehouse w gets max(0, mean + sd * z[p,t]), with mean and sd from world.py (see demand.py).
"""
from __future__ import annotations

import copy
import csv
import json
from dataclasses import dataclass
from pathlib import Path


def _num(v: str | None) -> float | None:
    """Turn a CSV cell into a number, or None when the cell is blank (blank = "no limit")."""
    return None if v is None or str(v).strip() == "" else float(v)


def _rows(path: Path) -> list[dict]:
    """Read a CSV file into a list of dicts, one per row, keyed by the header names."""
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


@dataclass
class Network:
    """A whole dataset. Dicts are keyed by IDs (or tuples of IDs) so lookups read naturally,
    e.g. net.offers[("S2", "P1")]["price"] is supplier S2's price for product P1."""
    name: str                                       # dataset folder name, e.g. "small" or "medium-supplygraph"
    products: dict[str, dict]                       # p -> {name, unit, holding, penalty, group}
    suppliers: dict[str, dict]                      # s -> {name, country, region, total_capacity}
    offers: dict[tuple[str, str], dict]             # (s, p) -> {price, capacity}
    warehouses: dict[str, dict]                     # w -> {name, region, capacity}
    lanes: dict[tuple[str, str], dict]              # (s, w) -> {lead, transport}
    demand: dict[tuple[str, str], dict]             # (w, p) -> {mean, sd}
    initial_inventory: dict[tuple[str, str], float]  # (w, p) -> units in stock at period 0
    params: dict                                    # contents of params.json
    # Disruptions do not change this data: they are edits of the model files (optimization_engine.py,
    # world.py) in a scenario folder, or an optional dataset copy there. See AGENT_GUIDE.md.

    # ---- derived views (computed from the data above, never stored)
    @property
    def periods(self) -> list[int]:
        """All period numbers of the horizon: 0, 1, ..., horizon_periods - 1."""
        return list(range(self.params["horizon_periods"]))

    @property
    def period_days(self) -> float:
        """Length of one period in days (7 for weekly data, 1 for daily data)."""
        return float(self.params["period_length_days"])

    def demand_pairs(self) -> list[tuple[str, str]]:
        """(warehouse, product) pairs with positive mean demand."""
        return [k for k, d in self.demand.items() if d["mean"] > 0]

    def routes(self) -> list[tuple[str, str, str]]:
        """(supplier, product, warehouse) combinations that can carry flow.

        A route exists when supplier s offers product p, s has a lane to warehouse w, and w needs p.
        """
        need = set(self.demand_pairs())
        return [(s, p, w) for (s, p) in self.offers for (s2, w) in self.lanes
                if s2 == s and (w, p) in need]

    def copy(self) -> "Network":
        """A fully independent copy, so a disruption can change the copy without touching the original."""
        return copy.deepcopy(self)


def load_dataset(path: str | Path) -> Network:
    """Read one dataset folder (e.g. datasets/small) into a Network, then validate it."""
    path = Path(path)
    params = json.loads((path / "params.json").read_text())
    # Each block below reads one CSV file and turns its rows into a dict keyed by IDs.
    products = {r["product_id"]: {"name": r["name"], "unit": r["unit"], "group": r.get("group", ""),
                                  "holding": float(r["holding_cost_per_period"]),
                                  "penalty": float(r["lost_sale_penalty"])}
                for r in _rows(path / "products.csv")}
    suppliers = {r["supplier_id"]: {"name": r["name"], "country": r["country"], "region": r["region"],
                                    "total_capacity": _num(r.get("total_capacity_per_period"))}
                 for r in _rows(path / "suppliers.csv")}
    offers = {(r["supplier_id"], r["product_id"]): {"price": float(r["unit_price"]),
                                                    "capacity": _num(r.get("capacity_per_period"))}
              for r in _rows(path / "supplier_products.csv")}
    warehouses = {r["warehouse_id"]: {"name": r["name"], "region": r["region"], "capacity": _num(r.get("capacity"))}
                  for r in _rows(path / "warehouses.csv")}
    lanes = {(r["supplier_id"], r["warehouse_id"]): {"lead": int(r["lead_time_periods"]),
                                                     "transport": float(r["transport_cost_per_unit"])}
             for r in _rows(path / "lanes.csv")}
    demand = {(r["warehouse_id"], r["product_id"]): {"mean": float(r["mean_per_period"]), "sd": float(r["sd_per_period"])}
              for r in _rows(path / "demand.csv")}
    inv = {(r["warehouse_id"], r["product_id"]): float(r["quantity"]) for r in _rows(path / "initial_inventory.csv")}
    net = Network(path.name, products, suppliers, offers, warehouses, lanes, demand, inv, params)
    validate(net)   # refuse to continue with broken data
    return net


def validate(net: Network) -> None:
    """Raise ValueError listing every problem found (all of them at once, not just the first)."""
    errs = []
    # Every offer must point to a known supplier and product.
    for (s, p) in net.offers:
        if s not in net.suppliers: errs.append(f"offer ({s},{p}): unknown supplier")
        if p not in net.products: errs.append(f"offer ({s},{p}): unknown product")
    # Every lane must join a known supplier and warehouse, and take at least one period
    # (the simulation needs a positive travel time).
    for (s, w), ln in net.lanes.items():
        if s not in net.suppliers: errs.append(f"lane ({s},{w}): unknown supplier")
        if w not in net.warehouses: errs.append(f"lane ({s},{w}): unknown warehouse")
        if ln["lead"] < 1: errs.append(f"lane ({s},{w}): lead time must be >= 1 period")
    # Demand must refer to known warehouses and products and cannot be negative.
    for (w, p), d in net.demand.items():
        if w not in net.warehouses: errs.append(f"demand ({w},{p}): unknown warehouse")
        if p not in net.products: errs.append(f"demand ({w},{p}): unknown product")
        if d["mean"] < 0 or d["sd"] < 0: errs.append(f"demand ({w},{p}): negative mean or sd")
    # Starting stock only makes sense where there is a demand row.
    for (w, p) in net.initial_inventory:
        if (w, p) not in net.demand: errs.append(f"initial inventory ({w},{p}): no demand row")
    # Every demand must be reachable by at least one route, otherwise it could never be served.
    served = {(w, p) for (_, p, w) in net.routes()}
    for (w, p) in net.demand_pairs():
        if (w, p) not in served:
            errs.append(f"demand ({w},{p}) has no supplier route (offer + lane)")
    # The planner only orders what arrives inside its lookahead window, so a lane whose lead time is
    # as long as the window would never be used.
    H, L = net.params["horizon_periods"], net.params["lookahead_periods"]
    max_lead = max(ln["lead"] for ln in net.lanes.values())
    if L <= max_lead:
        errs.append(f"lookahead ({L}) must exceed the longest lead time ({max_lead}) or those lanes are never used")
    if H < 1:
        errs.append("horizon_periods must be >= 1")
    if errs:
        raise ValueError(f"dataset {net.name!r} is invalid:\n  " + "\n  ".join(errs))
