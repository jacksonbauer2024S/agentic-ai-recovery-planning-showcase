"""The company data the modeler may see (requirement 23), built from the twin's loaded dataset.

HOW TO READ THIS FILE
  DatasetContext.load(path)      reads a dataset folder with twin.schema.load_dataset (the same loader the twin
                                 uses, so IDs and values are exactly what the model files will see)
    .ids                         {"supplier": set, "product": set, "warehouse": set}
    .summary()                   compact text for the parse prompt: every supplier / product / warehouse with
                                 its descriptive fields, and the time axis
    .focus(ids)                  detailed rows (offers, lanes, demand) for the IDs a disruption touches, for the
                                 draft prompt; large datasets are summarised, never pasted whole (mitigation 4)
    .match(text)                 deterministic lookup: which IDs a phrase like "Taiwan" or "plant 2115" can mean

When the SQLite store (requirement 21) is built, give it a loader that returns the same twin Network and this
module keeps working unchanged.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from twin.schema import Network, load_dataset


def _fmt(v) -> str:
    if v is None:
        return "none"
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


@dataclass
class DatasetContext:
    path: Path
    net: Network

    @classmethod
    def load(cls, path: str | Path) -> "DatasetContext":
        return cls(Path(path), load_dataset(path))

    # ---- identifiers
    @property
    def ids(self) -> dict[str, set[str]]:
        n = self.net
        return {"supplier": set(n.suppliers), "product": set(n.products), "warehouse": set(n.warehouses)}

    @property
    def all_ids(self) -> set[str]:
        return set().union(*self.ids.values())

    def time_axis(self) -> str:
        p = self.net.params
        days = p.get("period_length_days", 1)
        unit = "week" if days == 7 else "day" if days == 1 else f"{days}-day period"
        return (f"{p['horizon_periods']} periods of {days} day(s) each ('{unit}s'), numbered 0..{p['horizon_periods'] - 1}. "
                f"Period 0 is the first {unit} of the planning horizon. The planner looks {p['lookahead_periods']} "
                f"periods ahead. A user who counts {unit}s from 1 means period = their number - 1; if it is not "
                f"clear how the user counts, ask.")

    # ---- prompt text
    def summary(self) -> str:
        n = self.net
        out = [f"DATASET {self.path.name}", "TIME: " + self.time_axis(), "", "SUPPLIERS (id | name | country | region | total capacity per period | products offered)"]
        prods_by_s: dict[str, list[str]] = {}
        for (s, p) in n.offers:
            prods_by_s.setdefault(s, []).append(p)
        for s, r in n.suppliers.items():
            plist = prods_by_s.get(s, [])
            shown = ", ".join(plist[:12]) + (f" ... (+{len(plist) - 12})" if len(plist) > 12 else "")
            out.append(f"  {s} | {r.get('name', '')} | {r.get('country', '') or '-'} | {r.get('region', '') or '-'} | "
                       f"{_fmt(r.get('total_capacity'))} | {shown}")
        out += ["", "PRODUCTS (id | name | group | holding cost | lost-sale penalty)"]
        for p, r in n.products.items():
            out.append(f"  {p} | {r.get('name', '')} | {r.get('group', '') or '-'} | {_fmt(r.get('holding'))} | {_fmt(r.get('penalty'))}")
        out += ["", "WAREHOUSES / DEMAND POINTS (id | name | region | capacity)"]
        for w, r in n.warehouses.items():
            out.append(f"  {w} | {r.get('name', '')} | {r.get('region', '') or '-'} | {_fmt(r.get('capacity'))}")
        return "\n".join(out)

    def focus(self, ids: set[str], max_rows: int = 120) -> str:
        """Offers, lanes and demand rows that involve the given IDs (all rows when the dataset is small)."""
        n = self.net
        small = len(n.offers) + len(n.lanes) + len(n.demand) <= 3 * max_rows
        sel = (lambda *keys: True) if small or not ids else (lambda *keys: bool(ids & set(keys)))
        offers = [f"  {s},{p}: price {_fmt(r['price'])}, capacity {_fmt(r['capacity'])}"
                  for (s, p), r in n.offers.items() if sel(s, p)]
        lanes = [f"  {s}->{w}: lead {r['lead']} period(s), transport {_fmt(r['transport'])}"
                 for (s, w), r in n.lanes.items() if sel(s, w)]
        dem = [f"  {w},{p}: mean {_fmt(r['mean'])}, sd {_fmt(r['sd'])}" for (w, p), r in n.demand.items() if sel(w, p)]
        out = []
        for title, rows, total in (("OFFERS supplier,product (net.offers)", offers, len(n.offers)),
                                   ("LANES supplier->warehouse (net.lanes)", lanes, len(n.lanes)),
                                   ("DEMAND warehouse,product (net.demand)", dem, len(n.demand))):
            head = f"{title}: {len(rows)} of {total} rows shown" + ("" if small or not ids else " (rows touching the disruption's IDs)")
            out.append(head)
            out += rows[:max_rows] + ([f"  ... {len(rows) - max_rows} more"] if len(rows) > max_rows else [])
            out.append("")
        caps = [s for s, r in n.suppliers.items() if r.get("total_capacity") is not None]
        out.append("NOTE: capacity 'none' means NO LIMIT. Multiplying None fails, and a percentage of 'no limit' is "
                   "meaningless: when a supplier's per-product capacity is none, its shared total capacity "
                   f"(net.suppliers[s]['total_capacity']; set for {len(caps)} of {len(n.suppliers)} suppliers) is the "
                   "binding limit, and an outage must return 0.0 explicitly.")
        return "\n".join(out)

    # ---- deterministic lookup
    def match(self, text: str) -> dict[str, list[str]]:
        """IDs whose id, name, country or region appears in `text` (case-insensitive, whole words)."""
        t = " " + re.sub(r"[^a-z0-9]+", " ", text.lower()) + " "
        hits: dict[str, list[str]] = {}

        def norm(v) -> str:
            return re.sub(r"[^a-z0-9]+", " ", str(v or "").lower()).strip()

        tables = (("supplier", self.net.suppliers, ("name", "country", "region")),
                  ("product", self.net.products, ("name",)),
                  ("warehouse", self.net.warehouses, ("name", "region")))
        for kind, table, cols in tables:
            for i, r in table.items():
                keys = {norm(i)} | {norm(r.get(c)) for c in cols}
                digits = re.sub(r"\D", "", i)
                if digits and len(digits) >= 3:
                    keys.add(digits)                      # "plant 2115" -> PL2115
                if any(k and f" {k} " in t for k in keys):
                    hits.setdefault(kind, []).append(i)
        return hits
