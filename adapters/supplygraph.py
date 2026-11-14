"""Build datasets/medium-supplygraph from the SupplyGraph dataset (rp_supplynetpy_lp/data/SupplyGraph).

  python -m adapters.supplygraph

HOW TO READ THIS FILE
  An "adapter" turns one source of data into the twin's standard CSV format (see twin/schema.py).
  `main()` reads SupplyGraph's raw files, then writes the standard files in this order:
    products -> supplier_products (offers + capacities) -> suppliers -> warehouses -> lanes ->
    demand + initial_inventory -> params.json -> ASSUMPTIONS.md
  Generated values (prices, lead times, ...) come from one random generator with a fixed seed, so the
  dataset is identical every time this script runs. NOTE: the order of the random draws matters; adding
  a draw in the middle would change every generated value after it.

SupplyGraph raw files used (in data/SupplyGraph/Raw Dataset/Homogenoeus):
  Temporal Data/Unit/Sales Order.csv        daily sales per product (one column per product)
  Temporal Data/Unit/Production .csv        daily production per product
  Nodes/Nodes Type (Plant & Storage).csv    which plant makes which product, and which storage location it feeds
  Nodes/Node Types (Product Group and Subgroup).csv   product groups

Rules (decided with the user, 2026-11-13; every number is written to datasets/medium-supplygraph/ASSUMPTIONS.md):
  suppliers        the 25 plants
  products         the 40 products (the duplicated POP001L12P columns are added together)
  offers           the product-plant pairs in the plant/storage table
  warehouses       the 13 storage locations
  lanes            every plant -> every storage location; the recorded plant -> storage-location link is
                   the cheapest and fastest, other lanes get generated extra lead time and transport cost
  demand mean      sales orders of one real day, 30 Mar 2023, per product
  demand sd        each product's standard deviation of daily sales over all 221 days
  demand split     a warehouse's share of a product = number of the product's plants feeding it / total
  capacity         each product's average daily production / number of plants that make it
  supplier total   sum of its supplier-product capacities
  prices, lead times, transport, holding cost, penalty: generated (seeded)
  initial stock    7 days of mean demand
"""
from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]                     # the digital_twin/ folder
RAW = ROOT.parent / "rp_supplynetpy_lp" / "data" / "SupplyGraph" / "Raw Dataset" / "Homogenoeus"
OUT = ROOT / "datasets" / "medium-supplygraph"                             # where this adapter writes
BASE_DAY = "2023-03-30"                                        # the real day used as mean demand
SEED = 2026                                                    # seed for all generated values


def write(name: str, header: list[str], rows: list[list]) -> None:
    """Write one CSV file into the output folder (Unix line endings, so files are identical on any OS)."""
    with open(OUT / name, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def read_series(file: str) -> pd.DataFrame:
    """Read one SupplyGraph time series (rows = days, columns = products), indexed by date."""
    df = pd.read_csv(RAW / "Temporal Data" / "Unit" / file)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date")
    # The source lists POP001L12P twice (pandas renames the second copy "POP001L12P.1"): add them up.
    if "POP001L12P.1" in df.columns:
        df["POP001L12P"] = df["POP001L12P"] + df.pop("POP001L12P.1")
    return df


def main() -> None:
    rng = random.Random(SEED)          # the ONE random generator for every generated value below
    OUT.mkdir(parents=True, exist_ok=True)

    # ---- read the raw data
    sales, prod = read_series("Sales Order.csv"), read_series("Production .csv")
    groups = pd.read_csv(RAW / "Nodes" / "Node Types (Product Group and Subgroup).csv").drop_duplicates("Node")
    ps = pd.read_csv(RAW / "Nodes" / "Nodes Type (Plant & Storage).csv").drop_duplicates().dropna()
    ps["Plant"] = ps["Plant"].astype(int)
    ps["Storage Location"] = ps["Storage Location"].astype(int)

    products = sorted(sales.columns)
    plants = sorted(ps["Plant"].unique())
    sls = sorted(ps["Storage Location"].unique())             # storage locations = warehouses
    pid = {p: f"PL{p}" for p in plants}                        # plant 2115 -> supplier id "PL2115"
    wid = {s: f"SL{s}" for s in sls}                           # storage location 330 -> warehouse id "SL330"
    makers = ps.groupby("Node")["Plant"].apply(lambda s: sorted(set(s))).to_dict()              # product -> plants
    feeds = ps.groupby("Plant")["Storage Location"].apply(lambda s: sorted(set(s))).to_dict()   # plant -> storage locations

    # ---- products: generated base price, holding (25%/year), penalty (3x price)
    base_price = {p: round(rng.uniform(1.0, 5.0), 2) for p in products}
    gmap = groups.set_index("Node")["Group"].to_dict()
    write("products.csv", ["product_id", "name", "unit", "holding_cost_per_period", "lost_sale_penalty", "group"],
          [[p, p, "unit", round(base_price[p] * 0.25 / 365, 6), round(3 * base_price[p], 4), gmap.get(p, "")]
           for p in products])

    # ---- offers and capacities: one offer per product-plant pair
    avg_prod = prod.mean()            # average daily production per product over the 221 days
    offer_rows, cap_sp = [], {}
    for p in products:
        for pl in makers.get(p, []):
            cap = float(avg_prod[p]) / len(makers[p])      # split evenly across the plants that make p
            if cap <= 0:
                continue                                   # never produced: no capacity, so no offer
            cap_sp[(pl, p)] = cap
            price = round(base_price[p] * rng.uniform(0.95, 1.10), 4)   # each plant prices slightly differently
            offer_rows.append([pid[pl], p, price, round(cap, 4)])
    write("supplier_products.csv", ["supplier_id", "product_id", "unit_price", "capacity_per_period"], offer_rows)

    # ---- suppliers: total capacity = sum of the plant's product capacities
    total = defaultdict(float)
    for (pl, _), c in cap_sp.items():
        total[pl] += c
    write("suppliers.csv", ["supplier_id", "name", "country", "region", "total_capacity_per_period"],
          [[pid[pl], f"Plant {pl}", "Bangladesh", f"plant network {str(pl)[:2]}xx", round(total[pl], 4)]
           for pl in plants])
    write("warehouses.csv", ["warehouse_id", "name", "region", "capacity"],
          [[wid[s], f"Storage location {s}", "Bangladesh", ""] for s in sls])

    # ---- lanes: every plant to every storage location. The recorded link (from the data) is cheapest and
    # fastest; the others get 1-3 extra days and extra transport cost.
    lane_rows, max_lead = [], 0
    for pl in plants:
        home_lead = rng.randint(1, 2)                      # lead time of this plant's recorded link
        for s in sls:
            if s in feeds[pl]:
                lead, cost, src = home_lead, 0.03, "data (recorded plant -> storage link)"
            else:
                extra = rng.randint(1, 3)
                lead, cost, src = home_lead + extra, round(0.03 + 0.03 * extra + rng.uniform(0, 0.02), 4), "generated"
            max_lead = max(max_lead, lead)
            lane_rows.append([pid[pl], wid[s], lead, cost, src])
    write("lanes.csv", ["supplier_id", "warehouse_id", "lead_time_periods", "transport_cost_per_unit", "source"], lane_rows)

    # ---- demand: base-day mean, historical sd, split by plants feeding each storage location
    day = sales.loc[BASE_DAY]          # sales of every product on the base day
    sd = sales.std()                   # standard deviation of each product's daily sales
    dem_rows, inv_rows, zero_products, no_production = [], [], [], []
    for p in products:
        if day[p] <= 0:
            zero_products.append(p)    # no sales on the base day: no demand in the twin
            continue
        if not any((pl, p) in cap_sp for pl in makers.get(p, [])):
            no_production.append(p)   # sold but never produced in the 221 days: no capacity under the rule
            continue
        # Count, per storage location, how many of this product's plants feed it (a plant feeding two
        # locations counts for both). Each location's share of the demand is its count / total count.
        count = defaultdict(int)
        for pl in makers.get(p, []):
            for s in feeds[pl]:
                count[s] += 1
        n = sum(count.values())
        for s, k in sorted(count.items()):
            share = k / n
            dem_rows.append([wid[s], p, round(day[p] * share, 4), round(sd[p] * share, 4)])
            inv_rows.append([wid[s], p, round(7 * day[p] * share, 4)])    # 7 days of mean demand
    write("demand.csv", ["warehouse_id", "product_id", "mean_per_period", "sd_per_period"], dem_rows)
    write("initial_inventory.csv", ["warehouse_id", "product_id", "quantity"], inv_rows)

    # ---- settings: daily periods, 8 weeks, 2-week lookahead
    params = {"period_length_days": 1, "horizon_periods": 56, "lookahead_periods": 14,
              "planning_safety_factor": 1.0, "currency": "USD",
              "simulation": {"runs": 10, "seed": 42}}
    (OUT / "params.json").write_text(json.dumps(params, indent=2) + "\n")

    # ---- summary numbers for ASSUMPTIONS.md
    demand_products = [p for p in products if p not in zero_products and p not in no_production]
    tot_mean = float(day[demand_products].sum())
    tot_cap = sum(cap_sp.values())
    # products whose base-day demand exceeds their average production (short even without a disruption)
    short = [(p, float(day[p]), float(avg_prod[p])) for p in demand_products if day[p] > avg_prod[p]]
    short.sort(key=lambda r: r[1] - r[2], reverse=True)
    routes = sum(1 for (pl, p) in cap_sp for s in sls if (p in demand_products) and
                 any(r[0] == wid[s] and r[1] == p for r in dem_rows))
    short_lines = "\n".join(f"| {p} | {d:,.0f} | {c:,.0f} | {d / c:.1f}x |" for p, d, c in short[:12])

    # ---- ASSUMPTIONS.md: a record of every value and where it came from
    (OUT / "ASSUMPTIONS.md").write_text(f"""# Medium dataset: sources and assumptions

Built by `adapters/supplygraph.py` from SupplyGraph (Wasi, Islam & Akib, 2024, arXiv 2401.15299;
LGPL-2.1), an FMCG company in Bangladesh, 1 Jan - 9 Aug 2023. Generated values use seed {SEED}.

## Size
{len(products)} products ({len(demand_products)} with demand on the base day) · {len(plants)} suppliers (plants) ·
{len(sls)} warehouses (storage locations) · {len(offer_rows)} supplier-product offers · {len(lane_rows)} lanes ·
{routes} supplier-product-warehouse routes · 56 daily periods.

## Taken from the data
| Item | Rule |
|---|---|
| Suppliers | the {len(plants)} plants (`PL<code>`), region = plant network (19xx or 21xx) |
| Products | the {len(products)} products; the duplicated `POP001L12P` sales and production columns are added together |
| Offers | product-plant pairs from `Nodes Type (Plant & Storage).csv` |
| Warehouses | the {len(sls)} storage locations (`SL<code>`) |
| Recorded lanes | each plant's own storage location(s); plant 1920 feeds two (1130 and 2030) |
| Demand mean | sales orders on **{BASE_DAY}** (Thursday) per product: {tot_mean:,.0f} units in total, close to the 221-day average of 35,082 |
| Demand sd | each product's standard deviation of daily sales over all 221 days (Fridays and holidays included) |

## Derived by rule
| Item | Rule |
|---|---|
| Demand split | a warehouse's share of a product's demand = number of that product's plants feeding the warehouse / total (plant 1920 counts for both of its storage locations) |
| Capacity per supplier-product | product's average daily production over 221 days / number of plants making it |
| Supplier total capacity | sum of its supplier-product capacities (so it never binds on its own; it scales with supplier-wide disruptions) |
| Total capacity vs demand | capacity {tot_cap:,.0f} units/day vs base-day demand {tot_mean:,.0f} units/day ({tot_cap / tot_mean:.2f}x) |
| Initial inventory | 7 days of mean demand per warehouse and product |

## Generated (seed {SEED})
| Item | Rule |
|---|---|
| Base price per product | uniform $1.00-$5.00 per unit |
| Supplier-product price | base price x uniform 0.95-1.10 |
| Holding cost | 25% of the base price per year, per day = price x 0.25 / 365 |
| Lost-sale penalty | 3 x base price |
| Lead time, recorded lane | 1-2 days (one value per plant) |
| Lead time, other lanes | recorded lead time + 1-3 days; longest lane {max_lead} days |
| Transport cost | $0.03 per unit on the recorded lane; other lanes $0.03 + $0.03 per extra day + up to $0.02 |
| Planning safety factor | planner plans for mean + 1.0 x sd (decision to review) |
| Horizon, lookahead | 56 days, 14 days (lookahead must exceed the longest lead time) |
| Runs, seed | 10 runs (the medium model is larger), seed 42 |

## Consequences to keep in mind
- **Products with no sales on the base day get no demand:** {', '.join(zero_products)} ({len(zero_products)} products).
- **Some products are short of capacity even without a disruption**, because base-day demand exceeds their average production (largest gaps):

| Product | Base-day demand | Capacity (all plants) | Demand / capacity |
|---|---|---|---|
{short_lines}

- **Products sold on the base day but never produced in the data are left out of demand** (capacity would be zero under the rule, so every unit would be lost): {', '.join(no_production) or 'none'}. Their base-day sales: {float(day[no_production].sum()) if no_production else 0:,.0f} units.
- Historical sd is large relative to some base-day means, and draws are cut off at zero, so realized average demand is somewhat above the base-day mean for those products.
- In a period with a capacity loss, the supplier produces at the reduced rate and can ship at most its reduced capacity that period (stock above it is removed at the period start), which is what the planner assumes.

## Disruptions
Disruptions are not part of the dataset. Demonstration disruptions are scenario folders in `scenarios/medium-supplygraph/` (edited copies of the model files; see `AGENT_GUIDE.md`).
""")
    print(f"wrote {OUT}  (products {len(products)}, offers {len(offer_rows)}, lanes {len(lane_rows)}, routes {routes})")


if __name__ == "__main__":
    main()
