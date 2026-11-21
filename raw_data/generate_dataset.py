"""Generate a dataset (suppliers, demand, params, disruption templates) in data/generated/<size>/.

  python data/generate_dataset.py --size medium [--seed 7]

Presets
  small   the original example: 3 suppliers, 12 weeks, flat demand of 100/week (reproduced exactly)
  medium  6 suppliers, 26 weeks, seasonal demand around 300/week with noise. Total supplier capacity is
          about 1.5x mean demand and the two cheapest suppliers (China, Taiwan) cover only ~70% of it, so
          the LP has to mix suppliers and a disruption forces real re-planning.

Everything is computed from the preset and the seed, so the same command always gives the same files.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

OUT_ROOT = Path(__file__).parent / "generated"
SUPPLIER_FIELDS = ["supplier_id", "name", "country", "unit_cost", "lead_time_weeks", "capacity_per_week"]

PRESETS = {
    "small": {
        "horizon_weeks": 12,
        "suppliers": [
            ("S1", "Supplier A", "Vietnam", 11, 2, 60),
            ("S2", "Supplier B", "Taiwan", 10, 3, 80),
            ("S3", "Supplier C", "Mexico", 13, 1, 50),
        ],
        "demand": {"base": 100, "season_amp": 0, "season_period": 13, "noise_sd": 0},
        "initial_inventory": 300,
        "warehouse_capacity": 1200,
        "order_size": (5, 9),
        "disruptions": {  # (start, end) in weeks
            "taiwan_supplier_failure": ("supplier_failure", "S2", 100, 4, 12),
            "taiwan_capacity_loss": ("capacity_loss", "S2", 25, 3, 8),
            "vietnam_capacity_loss": ("capacity_loss", "S1", 20, 3, 8),
        },
    },
    "medium": {
        "horizon_weeks": 26,
        "suppliers": [
            ("S1", "Supplier A", "Vietnam", 11.0, 2, 90),
            ("S2", "Supplier B", "Taiwan", 10.0, 3, 130),
            ("S3", "Supplier C", "Mexico", 13.0, 1, 70),
            ("S4", "Supplier D", "China", 9.5, 4, 110),
            ("S5", "Supplier E", "India", 10.5, 3, 60),
            ("S6", "Supplier F", "USA", 15.0, 1, 50),
        ],
        "demand": {"base": 300, "season_amp": 45, "season_period": 13, "noise_sd": 15},
        "initial_inventory": 1200,
        "warehouse_capacity": 4000,
        "order_size": (10, 20),
        "disruptions": {
            "taiwan_supplier_failure": ("supplier_failure", "S2", 100, 6, 18),
            "taiwan_capacity_loss": ("capacity_loss", "S2", 40, 5, 14),
            "china_supplier_failure": ("supplier_failure", "S4", 100, 8, 16),
        },
    },
}

DESCRIPTIONS = {
    "supplier_failure": "{name} ({country}) accepts no orders in weeks {a}-{b}.",
    "capacity_loss": "{name} ({country}) loses {pct}% of its weekly capacity in weeks {a}-{b}.",
}


def demand_series(cfg: dict, horizon: int, rng: random.Random) -> list[int]:
    d = cfg["demand"]
    out = []
    for t in range(1, horizon + 1):
        season = d["season_amp"] * math.sin(2 * math.pi * (t - 1) / d["season_period"])
        noise = rng.gauss(0, d["noise_sd"]) if d["noise_sd"] else 0.0
        out.append(max(0, round(d["base"] + season + noise)))
    return out


def params(cfg: dict) -> dict:
    lo, hi = cfg["order_size"]
    return {
        "horizon_weeks": cfg["horizon_weeks"],
        "initial_inventory": cfg["initial_inventory"],
        "holding_cost_per_unit_week": 0.2,
        "lost_demand_penalty": 50,
        "simple_simulation": {"demand_sd": max(10, cfg["demand"]["noise_sd"]), "runs": 500, "seed": 42},
        "simulation": {
            "days_per_week": 7,
            "reorder_point_s": 450 if cfg["horizon_weeks"] == 12 else round(4.5 * cfg["demand"]["base"]),
            "order_up_to_S": 550 if cfg["horizon_weeks"] == 12 else round(5.5 * cfg["demand"]["base"]),
            "warehouse_capacity": cfg["warehouse_capacity"],
            "supplier_storage_capacity": 1500 if cfg["horizon_weeks"] == 12 else 15 * cfg["demand"]["base"],
            "customer_orders_per_day": round(cfg["demand"]["base"] / 7 / ((lo + hi) / 2), 4)
            if cfg["horizon_weeks"] != 12 else 2,
            "order_size_min": lo,
            "order_size_max": hi,
            "runs": 50,
            "seed": 42,
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", choices=sorted(PRESETS), required=True)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    cfg = PRESETS[a.size]
    rng = random.Random(f"{a.size}-{a.seed}")
    out = OUT_ROOT / a.size
    (out / "disruptions").mkdir(parents=True, exist_ok=True)

    with open(out / "suppliers.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(SUPPLIER_FIELDS)
        w.writerows([[f"{v:g}" if isinstance(v, float) else v for v in row] for row in cfg["suppliers"]])
    with open(out / "demand.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["week", "demand"])
        w.writerows(enumerate(demand_series(cfg, cfg["horizon_weeks"], rng), start=1))
    (out / "params.json").write_text(json.dumps(params(cfg), indent=2) + "\n")

    by_id = {s[0]: s for s in cfg["suppliers"]}
    for key, (dtype, sid, pct, start, end) in cfg["disruptions"].items():
        _, name, country, *_ = by_id[sid]
        template = {
            "disruption_name": key.replace("_", " ").capitalize().replace("Taiwan", "Taiwan")
            .replace("china", "China").replace("vietnam", "Vietnam"),
            "disruption_type": dtype, "supplier_id": sid, "impact_pct": pct,
            "start_week": start, "end_week": end,
            "description": DESCRIPTIONS[dtype].format(name=name, country=country, pct=pct, a=start, b=end),
            "location": country,
        }
        (out / "disruptions" / f"{key}.json").write_text(json.dumps(template, indent=2) + "\n")
    print(f"wrote {out}/: suppliers.csv, demand.csv, params.json, disruptions/ ({len(cfg['disruptions'])} templates)")


if __name__ == "__main__":
    main()
