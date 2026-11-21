"""Build datasets/medium-brunel from the Brunel supply chain logistics dataset (raw_data/Brunel).

  python -m adapters.brunel

HOW TO READ THIS FILE
  An "adapter" turns one source of data into the twin's standard CSV format (see twin/schema.py).
  Brunel is an order-routing dataset (one day of orders, plants with daily ORDER capacities, freight-rate
  tables), so it needs more translation than the other levels. `main()`:
    1. reads the workbook's sheets,
    2. puts every order into a product FAMILY (products grouped by the plants allowed to make them for
       that order's customer) and into a DEMAND POINT (one of the 9 largest customers, or "all others"),
    3. computes costs per order (warehouse cost and freight) and lead times from the data,
    4. writes the standard files and ASSUMPTIONS.md.

Decisions (with the user, 2026-11-13; every number is written to datasets/medium-brunel/ASSUMPTIONS.md):
  unit             1 unit = 1 ORDER (Brunel's plant capacity is counted in orders per day)
  products         20 product families: orders grouped by their set of allowed plants (ProductsPerPlant,
                   with the VMI rule: a plant listed in VmiCustomers may only serve its listed customers)
  suppliers        the 19 plants; daily order capacity = the supplier's total capacity, shared by all families
  demand points    the 9 largest customers + "all other customers", all receiving at PORT09
  demand mean      the snapshot's orders per (demand point, family), scaled so the PLANT03-only family uses
                   85% of PLANT03's capacity (Brunel's single day has more orders than total capacity)
  demand sd        sqrt(mean) (Poisson-like: counts of independent orders)
Filled in from the data or by the same rules as medium-supplygraph (listed in ASSUMPTIONS.md):
  price per order  plant's warehouse cost per unit x the family's average units per order
  freight, lead    cheapest carrier lane from the plant's port to PORT09, valued at the real order weights
  holding, penalty 25% of the order value per year; 3 x order value per lost order; 7 days of starting stock
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]                                  # the digital_twin/ folder
XLSX = ROOT / "raw_data" / "Brunel" / "brunel-data.xlsx"
OUT = ROOT / "datasets" / "medium-brunel"
DEST = "PORT09"            # every Brunel order goes to this port
TOP_CUSTOMERS = 9          # the largest customers become their own demand points; the rest are grouped
BOTTLENECK = "PLANT03"     # the plant that alone can make ~75% of orders
TARGET_LOAD = 0.85         # its single-plant family uses 85% of its capacity in the scaled demand
HORIZON, LOOKAHEAD, STOCK_DAYS = 56, 21, 7


def write(name: str, header: list[str], rows: list[list]) -> None:
    """Write one CSV file into the output folder (Unix line endings, so files are identical on any OS)."""
    with open(OUT / name, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def cheapest_lane(rates: pd.DataFrame, ports: list[str], weights: np.ndarray) -> dict | None:
    """Cheapest carrier option from any of the plant's ports to PORT09, valued at the real order weights.

    A freight option is one (carrier, service, mode) on one origin port. Its rate table has weight brackets;
    an order of weight W costs max(minimum cost, rate x W) in the bracket that contains W. The option's
    cost per order is the average over all order weights (options covering < 95% of weights are skipped).
    """
    best = None
    for port in ports:
        sub = rates[(rates["orig_port_cd"] == port) & (rates["dest_port_cd"] == DEST)]
        for key, g in sub.groupby(["Carrier", "svc_cd", "mode_dsc"]):
            lo, hi = g["minm_wgh_qty"].values, g["max_wgh_qty"].values
            mc, rt = g["minimum cost"].values, g["rate"].values
            costs = []
            for w in weights:
                m = (lo <= w) & (w <= hi)
                if m.any():
                    costs.append(max(mc[m][0], rt[m][0] * w))
            if len(costs) < 0.95 * len(weights):
                continue
            c = float(np.mean(costs))
            if best is None or c < best["cost"]:
                best = {"cost": c, "days": int(g["tpt_day_cnt"].iloc[0]), "port": port,
                        "carrier": key[0], "service": key[1], "mode": key[2]}
    return best


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    # ---- 1. read the workbook (column names have stray spaces in the source)
    xl = pd.read_excel(XLSX, sheet_name=None)
    for df in xl.values():
        df.columns = [str(c).strip() for c in df.columns]
    orders, rates = xl["OrderList"], xl["FreightRates"]
    rates["mode_dsc"] = rates["mode_dsc"].str.strip()
    cap = xl["WhCapacities"].set_index("Plant ID")["Daily Capacity"].astype(float).to_dict()   # orders/day
    whcost = xl["WhCosts"].set_index("WH")["Cost/unit"].to_dict()                              # $ per unit
    makers = xl["ProductsPerPlant"].groupby("Product ID")["Plant Code"].apply(set).to_dict()
    vmi = xl["VmiCustomers"].groupby("Plant Code")["Customers"].apply(set).to_dict()
    ports = xl["PlantPorts"].groupby("Plant Code")["Port"].apply(list).to_dict()
    plants = sorted(cap)

    # ---- 2a. product family of each order: the plants allowed to make that product for that customer
    def allowed(row) -> tuple[str, ...]:
        return tuple(sorted(p for p in makers.get(row["Product ID"], set())
                            if p in cap and (p not in vmi or row["Customer"] in vmi[p])))
    orders["plants"] = orders.apply(allowed, axis=1)
    fam_sizes = orders["plants"].value_counts()                      # largest family first
    fam_id = {s: f"F{i + 1:02d}" for i, s in enumerate(fam_sizes.index)}
    # plain dict lookup: Series.map with tuple keys can turn them into a MultiIndex and fail
    orders["family"] = [fam_id[t] for t in orders["plants"]]

    # ---- 2b. demand point of each order: one of the largest customers, or "all others"
    top = orders["Customer"].value_counts().head(TOP_CUSTOMERS).index.tolist()
    point_id = {c: f"C{i + 1:02d}" for i, c in enumerate(top)}
    orders["point"] = orders["Customer"].map(point_id).fillna("COTH")

    # ---- 2c. demand scaling: the bottleneck's single-plant family runs at TARGET_LOAD of its capacity
    only_bottleneck = int(fam_sizes.get((BOTTLENECK,), 0))
    scale = TARGET_LOAD * cap[BOTTLENECK] / only_bottleneck

    # ---- 3. costs per order and lead times
    units = orders.groupby("family")["Unit quantity"].mean()            # average units per order, per family
    lanes = {}
    for pl in plants:
        if ports[pl] == [DEST]:
            # The plant sits at the destination port (its historical orders were customer pickups, CRF):
            # no freight, and the minimum lead time of one day.
            lanes[pl] = {"cost": 0.0, "days": 1, "port": DEST, "carrier": "-", "service": "CRF", "mode": "none"}
        else:
            ln = cheapest_lane(rates, ports[pl], orders["Weight"].values)
            ln["days"] = max(1, ln["days"])                             # the twin needs at least one period
            lanes[pl] = ln

    # ---- 4. write the standard files
    fam_plants = {fam_id[s]: list(s) for s in fam_sizes.index}
    value = {f: float(np.mean([whcost[p] * units[f] for p in fam_plants[f]])) for f in fam_plants}  # order value
    write("products.csv", ["product_id", "name", "unit", "holding_cost_per_period", "lost_sale_penalty", "group"],
          [[f, " or ".join(fam_plants[f]) + " family", "order", round(value[f] * 0.25 / 365, 6),
            round(3 * value[f], 4), f"{len(fam_plants[f])} plant(s)"] for f in fam_plants])
    write("supplier_products.csv", ["supplier_id", "product_id", "unit_price", "capacity_per_period"],
          [[p, f, round(whcost[p] * units[f], 4), ""] for f in fam_plants for p in fam_plants[f]])
    write("suppliers.csv", ["supplier_id", "name", "country", "region", "total_capacity_per_period"],
          [[p, p, "", f"ships via {lanes[p]['port']}", cap[p]] for p in plants])
    point_names = {v: k for k, v in point_id.items()}
    points = [point_id[c] for c in top] + ["COTH"]
    write("warehouses.csv", ["warehouse_id", "name", "region", "capacity"],
          [[w, f"customer {point_names[w]}" if w in point_names else "all other customers", DEST, ""] for w in points])
    write("lanes.csv", ["supplier_id", "warehouse_id", "lead_time_periods", "transport_cost_per_unit", "source"],
          [[p, w, lanes[p]["days"], round(lanes[p]["cost"], 4),
            f"{lanes[p]['carrier']} {lanes[p]['service']} {lanes[p]['mode']} from {lanes[p]['port']}"]
           for p in plants for w in points])
    counts = orders.groupby(["point", "family"]).size()
    dem_rows, inv_rows = [], []
    for (w, f), n in sorted(counts.items()):
        mean = n * scale
        dem_rows.append([w, f, round(mean, 4), round(float(np.sqrt(mean)), 4)])
        inv_rows.append([w, f, round(STOCK_DAYS * mean, 4)])
    write("demand.csv", ["warehouse_id", "product_id", "mean_per_period", "sd_per_period"], dem_rows)
    write("initial_inventory.csv", ["warehouse_id", "product_id", "quantity"], inv_rows)
    params = {"period_length_days": 1, "horizon_periods": HORIZON, "lookahead_periods": LOOKAHEAD,
              "planning_safety_factor": 1.0, "currency": "USD", "simulation": {"runs": 10, "seed": 42}}
    (OUT / "params.json").write_text(json.dumps(params, indent=2) + "\n")

    # ---- ASSUMPTIONS.md
    total_mean = sum(r[2] for r in dem_rows)
    fam_lines = "\n".join(f"| {f} | {' or '.join(fam_plants[f])} | {int(fam_sizes[tuple(fam_plants[f])]):,} | "
                          f"{fam_sizes[tuple(fam_plants[f])] * scale:,.1f} | {units[f]:,.0f} |" for f in fam_plants)
    lane_lines = "\n".join(f"| {p} | {cap[p]:,.0f} | ${whcost[p]:.3f} | {lanes[p]['port']} | {lanes[p]['carrier']} "
                           f"{lanes[p]['service']} {lanes[p]['mode']} | {lanes[p]['days']} | ${lanes[p]['cost']:.2f} |"
                           for p in plants)
    point_lines = "\n".join(f"| {w} | {point_names.get(w, 'all other customers')} | "
                            f"{int((orders['point'] == w).sum()):,} |" for w in points)
    (OUT / "ASSUMPTIONS.md").write_text(f"""# Medium-Brunel dataset: sources and assumptions

Built by `adapters/brunel.py` from the Brunel University supply chain logistics dataset (Dzalbs & Kalganova;
`brunel-data.xlsx`). The data is one day of orders (26 May 2013, {len(orders):,} orders) routed from 19 plants to
one destination port, {DEST}, plus the network's current constraints. Nothing in this dataset is random.

## How Brunel maps to the twin
| Twin element | Brunel source | Rule |
|---|---|---|
| Unit | - | **1 unit = 1 order** (plant capacity is counted in orders per day) |
| Suppliers | WhCapacities, WhCosts | the 19 plants; daily order capacity = total capacity shared by all families |
| Products | ProductsPerPlant, VmiCustomers | **{len(fam_plants)} families**: orders grouped by their set of allowed plants; a VMI plant may only serve its listed customers |
| Demand points | OrderList customers | the {TOP_CUSTOMERS} largest customers + "all other customers" (COTH), all at {DEST} |
| Offers | ProductsPerPlant | every allowed plant of a family |
| Lanes | PlantPorts, FreightRates | every plant -> every demand point (same port, so lanes differ by plant only) |

## Demand
- Mean = the snapshot's orders per (demand point, family) x **{scale:.4f}**. The scale makes the PLANT03-only family
  ({only_bottleneck:,} orders) use {TARGET_LOAD:.0%} of PLANT03's {cap[BOTTLENECK]:,.0f} orders/day. Brunel's day has
  {len(orders):,} orders against {sum(cap.values()):,.0f} orders/day of total capacity, so it cannot be used unscaled.
- Total mean demand: **{total_mean:,.1f} orders/day**.
- sd = sqrt(mean) (Poisson-like). Small cells (mean below 1) are cut off at zero in the simulation, so their realized
  mean is slightly higher.

| Family | Allowed plants | Snapshot orders | Mean orders/day | Avg units/order |
|---|---|---|---|---|
{fam_lines}

| Demand point | Customer | Snapshot orders |
|---|---|---|
{point_lines}

## Costs and lead times
| Item | Rule |
|---|---|
| Price per order (supplier-family) | plant's warehouse cost per unit x the family's average units per order |
| Freight per order, lead time | cheapest carrier option from the plant's port to {DEST}: cost = max(minimum cost, rate x weight) in the order's weight bracket, averaged over all {len(orders):,} order weights; lead time = that option's transit days (at least 1) |
| PLANT16 | sits at {DEST} (its historical orders were customer pickups, CRF): freight $0, lead time 1 day |
| Holding cost | 25% of the order value per year (order value = mean price over the family's plants), per day |
| Lost-order penalty | 3 x order value |
| Starting stock | {STOCK_DAYS} days of mean demand per demand point and family |
| Horizon, lookahead | {HORIZON} days, {LOOKAHEAD} days (must exceed the longest lead time, {max(l['days'] for l in lanes.values())} days) |
| Planning safety factor, runs, seed | 1.0, 10 runs, seed 42 |

| Plant | Capacity (orders/day) | Warehouse cost / unit | Port | Cheapest option | Lead (days) | Freight / order |
|---|---|---|---|---|---|---|
{lane_lines}

## Consequences to keep in mind
- **Little supplier choice:** most orders can only go to PLANT03, so most recovery has to come from timing and
  stock, not from switching plants. The flexible families (PLANT03 with PLANT02, 04, 05, 09, 10, ...) are where
  re-planning can move volume.
- **Units are orders:** an order of 235 units and one of 562,000 units count the same toward capacity, as in Brunel.
- **Freight per lane is averaged over all order weights,** not the weights of the families that use the lane.
- Carrier V44_3 (discontinued, CRF only) does not appear in the rate tables and is not used.

## Disruptions
Disruptions are not part of the dataset. Demonstration disruptions are scenario folders in `scenarios/medium-brunel/` (edited copies of the model files; see `AGENT_GUIDE.md`).
""")
    print(f"wrote {OUT}  (families {len(fam_plants)}, plants {len(plants)}, demand points {len(points)}, "
          f"mean demand {total_mean:,.0f} orders/day)")


if __name__ == "__main__":
    main()
