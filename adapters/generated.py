"""Build datasets/small from the generated small dataset (rp_supplynetpy_lp/data/generated/small).

  python -m adapters.generated

HOW TO READ THIS FILE
  An "adapter" turns one source of data into the twin's standard CSV format (see twin/schema.py).
  `main()` writes the files one by one, in this order:
    products -> suppliers -> supplier_products (offers) -> warehouses -> lanes -> demand ->
    initial_inventory -> params.json -> ASSUMPTIONS.md
  Values taken from the original small example are read from its files; everything added for the twin
  is set in this script and listed in ASSUMPTIONS.md.

Keeps the small dataset's logic (3 suppliers: Vietnam, Taiwan, Mexico; 12 weekly periods; product A with
demand 100/week, 300 units in stock, holding 0.20, penalty 50) and extends it to the twin's format:
a second product, two warehouses, lanes with transport costs, a shared supplier capacity, random demand.
Every added value is written to datasets/small/ASSUMPTIONS.md.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]                                   # the digital_twin/ folder
SMALL = ROOT.parent / "rp_supplynetpy_lp" / "data" / "generated" / "small"   # the original example's data
OUT = ROOT / "datasets" / "small"                                            # where this adapter writes


def write(name: str, header: list[str], rows: list[list]) -> None:
    """Write one CSV file into the output folder (Unix line endings, so files are identical on any OS)."""
    with open(OUT / name, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # Read the original small example: its suppliers, weekly demand and parameters.
    small_sup = list(csv.DictReader(open(SMALL / "suppliers.csv")))
    small_dem = [float(r["demand"]) for r in csv.DictReader(open(SMALL / "demand.csv"))]
    sp = json.loads((SMALL / "params.json").read_text())
    base_demand = sum(small_dem) / len(small_dem)                     # 100 / week

    # ---- products: A comes from the original example, B is added
    split = {"W1": 0.6, "W2": 0.4}                                     # demand split between warehouses
    products = [["P1", "Product A", "unit", sp["holding_cost_per_unit_week"], sp["lost_demand_penalty"], "A"],
                ["P2", "Product B", "unit", 0.30, 60, "B"]]
    mean = {"P1": base_demand, "P2": 60.0}                             # total demand per week, per product
    cv = 0.10                                                          # sd = 10% of mean (the earlier example's simple simulation used sd 10 for 100)
    write("products.csv", ["product_id", "name", "unit", "holding_cost_per_period", "lost_sale_penalty", "group"], products)

    # ---- suppliers, with a shared total capacity for S1 and S3 (blank for S2 = no shared cap)
    total_cap = {"S1": 80, "S2": "", "S3": 70}                         # shared caps (S1: 60 + 30 > 80; S3: 50 + 40 > 70)
    region = {"Vietnam": "Southeast Asia", "Taiwan": "East Asia", "Mexico": "North America"}
    write("suppliers.csv", ["supplier_id", "name", "country", "region", "total_capacity_per_period"],
          [[r["supplier_id"], r["name"], r["country"], region[r["country"]], total_cap[r["supplier_id"]]] for r in small_sup])

    # ---- offers: who sells which product, at what price and weekly capacity
    offers = [[r["supplier_id"], "P1", r["unit_cost"], r["capacity_per_week"]] for r in small_sup]   # product A: as in the original
    offers += [["S1", "P2", 15, 30], ["S3", "P2", 17, 40]]             # Taiwan does not make product B
    write("supplier_products.csv", ["supplier_id", "product_id", "unit_price", "capacity_per_period"], offers)

    # ---- two warehouses, no storage limit (blank capacity)
    write("warehouses.csv", ["warehouse_id", "name", "region", "capacity"],
          [["W1", "Warehouse North", "North", ""], ["W2", "Warehouse South", "South", ""]])

    # ---- lanes: every supplier ships to both warehouses. W1 uses the original lead times; W2 is one week
    # further for Vietnam. Values per supplier: (extra weeks to W2, transport cost to W1, transport cost to W2).
    lead = {r["supplier_id"]: int(r["lead_time_weeks"]) for r in small_sup}
    lanes = []
    for s, (w2_extra, t1, t2) in {"S1": (1, 0.5, 0.8), "S2": (0, 0.4, 0.6), "S3": (0, 0.3, 0.2)}.items():
        lanes += [[s, "W1", lead[s], t1, "small dataset lead time"],
                  [s, "W2", lead[s] + w2_extra, t2, "generated"]]
    write("lanes.csv", ["supplier_id", "warehouse_id", "lead_time_periods", "transport_cost_per_unit", "source"], lanes)

    # ---- demand per warehouse (mean and sd), and starting stock, both split 60/40
    write("demand.csv", ["warehouse_id", "product_id", "mean_per_period", "sd_per_period"],
          [[w, p, round(mean[p] * f, 4), round(mean[p] * f * cv, 4)] for p in mean for w, f in split.items()])
    init = {"P1": sp["initial_inventory"], "P2": 3 * mean["P2"]}       # B: 3 weeks of demand, like A's 300
    write("initial_inventory.csv", ["warehouse_id", "product_id", "quantity"],
          [[w, p, round(init[p] * f, 4)] for p in init for w, f in split.items()])

    # ---- settings: weekly periods, 4-week lookahead (must exceed the longest lead time, 3 weeks)
    params = {"period_length_days": 7, "horizon_periods": sp["horizon_weeks"], "lookahead_periods": 4,
              "planning_safety_factor": 1.0, "currency": "USD",
              "simulation": {"runs": 50, "seed": 42}}
    (OUT / "params.json").write_text(json.dumps(params, indent=2) + "\n")

    # ---- ASSUMPTIONS.md: a record of every value and where it came from
    (OUT / "ASSUMPTIONS.md").write_text(f"""# Small dataset: sources and assumptions

Built by `adapters/generated.py` from `rp_supplynetpy_lp/data/generated/small` (the original generated example).

## Taken from the small dataset
| Item | Value |
|---|---|
| Suppliers | S1 Supplier A (Vietnam), S2 Supplier B (Taiwan), S3 Supplier C (Mexico) |
| Product A prices / capacities per week | S1 $11 / 60, S2 $10 / 80, S3 $13 / 50 |
| Lead times to warehouse W1 | S1 2, S2 3, S3 1 weeks |
| Horizon | {sp['horizon_weeks']} weekly periods |
| Product A demand | {base_demand:g} units / week in total |
| Product A starting stock | {sp['initial_inventory']} units in total |
| Product A holding cost / penalty | ${sp['holding_cost_per_unit_week']} per unit-week / ${sp['lost_demand_penalty']} per lost unit |

## Added for the twin (generated or chosen)
| Item | Value | Why |
|---|---|---|
| Second product (B) | 60 units / week, holding $0.30, penalty $60 | exercise multi-product logic at the smallest size |
| Product B offers | S1 $15 / 30 per week, S3 $17 / 40 per week; S2 does not make B | partial offers |
| Shared supplier capacity | S1 80 / week, S3 70 / week (both below the sum of their product caps); S2 none | exercise the shared cap |
| Two warehouses | W1 North gets 60% of each product's demand, W2 South 40% | multi-warehouse network |
| Lead times to W2 | S1 3 weeks (one more than to W1), S2 3, S3 1 | generated |
| Transport cost per unit | S1 $0.50 / $0.80, S2 $0.40 / $0.60, S3 $0.30 / $0.20 (to W1 / W2) | generated |
| Demand variability | normal, sd = 10% of the mean, one shock per product per week shared by both warehouses | the original simple simulation used sd 10 for a mean of 100 |
| Product B starting stock | 3 weeks of demand (180), split 60/40 | same cover as product A |
| Planning safety factor | planner plans for mean + 1.0 x sd | buffer against random demand (decision to review) |
| Lookahead | 4 weeks | must exceed the longest lead time (3) |
| Runs, seed | 50, 42 | |

## Disruptions
Disruptions are not part of the dataset. Demonstration disruptions are scenario folders in `scenarios/small/` (edited copies of the model files; see `AGENT_GUIDE.md`).
""")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
