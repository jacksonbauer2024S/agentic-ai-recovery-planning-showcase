"""Derived metrics and charts for the Streamlit results section.

HOW TO READ THIS FILE
  Every function takes the dict loaded from a sim_results.json file and returns either a plain value, a
  pandas DataFrame, or an Altair chart. There are no Streamlit calls here, so each piece can be tested alone
  (like ui/data_views.py).

  Derived metrics
    period_unit(res)                 "day", "week" or "period" (from size.period_length_days)
    changed_suppliers(res)           suppliers named in model_changes (marked as disrupted in the charts)
    recovery_kpis(res)               time to normal, lost units during/after the disruption, peak loss
    cost_ranges_overlap(res, a, b)   True when the 5-95% cost ranges of two scenarios overlap (noise)

  Service (suggestion 1)
    fill_rate_frame(res, by)         long table: item, scenario, demand served (%)
    fill_rate_table(res, by)         wide table with the changes in percentage points
    fill_rate_chart(frame, title)    dumbbell chart: one line per product / warehouse across scenarios

  Over time (suggestions 2, 3)
    flow_frame(res, scenario)        per period: demand, served, lost
    flow_chart(frame, start, end)    served + lost stacked area, demand outline, disruption band
    refused_frame(res)               per period refused units (only scenarios that refused orders)
    refused_chart(frame, start, end) refused units over time

  Cost (suggestion 4)
    cost_frame(res)                  mean total cost and its 5-95% run range per scenario
    cost_chart(frame)                bars with run-range whiskers

  Suppliers and orders (suggestions 6, 7)
    supplier_mix_frame(res, top)     share of units received by supplier, grouped as "Other suppliers"
    supplier_mix_chart(frame, order) normalised stacked bars, one row per scenario
    orders_frame(res, supplier)      accepted orders per period for one supplier (first run only)
    orders_chart(frame, start, end)  order plan over time per scenario
    ordered_vs_received_frame(res)   ordered (run 1) and received (averaged) units per supplier
"""
from __future__ import annotations

import re

import altair as alt
import numpy as np
import pandas as pd

SCENARIO_ORDER = ("nominal", "do_nothing", "recovery")
SCENARIO_LABELS = {
    "nominal": "Normal conditions",
    "do_nothing": "Disruption, no re-plan",
    "recovery": "Disruption, re-planned",
}
SCENARIO_SHORT = {"nominal": "Normal", "do_nothing": "No re-plan", "recovery": "Re-planned"}
SCENARIO_COLORS = {"nominal": "#1baf7a", "do_nothing": "#eb6834", "recovery": "#2a78d6"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
BAND = "#8a8984"


def period_unit(res: dict) -> str:
    """Name of one period, from its length in days."""
    days = float(res["size"]["period_length_days"])
    return {1.0: "day", 7.0: "week"}.get(days, f"{days:g}-day period")


def changed_suppliers(res: dict) -> list[str]:
    """Supplier IDs named in the model changes, in the order they first appear."""
    changes = res.get("model_changes") or {}
    lines = (changes.get("world_parameters") or []) + (changes.get("planner_parameters") or [])
    out: list[str] = []
    for line in lines:
        match = re.match(r"^[^\[]+\[([^\]]*)\]", line)
        if match:
            supplier = match.group(1).split(",")[0].strip()
            if supplier and supplier not in out:
                out.append(supplier)
    return out


def recovery_kpis(res: dict) -> dict:
    """Time to normal and lost-unit measures.

    "Normal" is the 95th percentile of the nominal scenario's lost units per period. A scenario is back to
    normal after the disruption when its lost units stay at or below that level for three periods.
    """
    scenarios = res["scenarios"]
    end = int(res["disruption_template"]["end_period"])
    nominal_lost = np.asarray(scenarios["nominal"]["per_period_mean"]["lost"], dtype=float)
    threshold = max(float(np.percentile(nominal_lost, 95)) if nominal_lost.size else 0.0, 1e-9)

    def time_to_normal(scenario: str) -> int | None:
        lost = scenarios[scenario]["per_period_mean"]["lost"]
        start = end + 1
        if start >= len(lost):
            return 0
        sustain = min(3, len(lost) - start)
        for t in range(start, len(lost) - sustain + 1):
            if all(float(v) <= threshold for v in lost[t:t + sustain]):
                return t - end
        return None

    def lost_after_end(scenario: str) -> float:
        return float(np.sum(scenarios[scenario]["per_period_mean"]["lost"][end + 1:]))

    return {
        "threshold": threshold,
        "unit": period_unit(res),
        "time_to_normal": {k: time_to_normal(k) for k in SCENARIO_ORDER},
        "lost_area": {k: float(np.sum(scenarios[k]["per_period_mean"]["lost"])) for k in SCENARIO_ORDER},
        "lost_after_end": {k: lost_after_end(k) for k in SCENARIO_ORDER},
        "peak_lost": {k: float(np.max(scenarios[k]["per_period_mean"]["lost"])) for k in SCENARIO_ORDER},
    }


def cost_ranges_overlap(res: dict, first: str = "do_nothing", second: str = "recovery") -> bool:
    """True when the 5-95% cost ranges overlap, so the difference is within run-to-run noise."""
    a = res["scenarios"][first].get("overall_cost_p5_p95") or [0.0, 0.0]
    b = res["scenarios"][second].get("overall_cost_p5_p95") or [0.0, 0.0]
    return not (a[1] < b[0] or b[1] < a[0])


# ---- service: per product and per customer / warehouse
def fill_rate_frame(res: dict, by: str) -> pd.DataFrame:
    """Long table of demand served (%): one row per item and scenario."""
    key = "fill_rate_by_product" if by.startswith("product") else "fill_rate_by_warehouse"
    scenarios = res["scenarios"]
    ids = sorted({item for k in SCENARIO_ORDER for item in (scenarios[k].get(key) or {})})
    rows = []
    for item in ids:
        for k in SCENARIO_ORDER:
            value = (scenarios[k].get(key) or {}).get(item)
            if value is not None:
                rows.append({"id": item, "scenario": k, "label": SCENARIO_LABELS[k], "pct": float(value) * 100})
    return pd.DataFrame(rows, columns=["id", "scenario", "label", "pct"])


def fill_rate_table(res: dict, by: str) -> pd.DataFrame:
    """Wide table: each scenario's demand served and the two meaningful changes, in percentage points."""
    frame = fill_rate_frame(res, by)
    name = "Product" if by.startswith("product") else "Customer / warehouse"
    if frame.empty:
        return pd.DataFrame(columns=[name])
    wide = frame.pivot(index="id", columns="scenario", values="pct").reindex(columns=list(SCENARIO_ORDER))
    wide = wide.reset_index().rename(columns={"id": name, **{k: SCENARIO_LABELS[k] for k in SCENARIO_ORDER}})
    wide["Re-plan vs no re-plan (pts)"] = (
        wide[SCENARIO_LABELS["recovery"]] - wide[SCENARIO_LABELS["do_nothing"]])
    wide["No re-plan vs normal (pts)"] = (
        wide[SCENARIO_LABELS["do_nothing"]] - wide[SCENARIO_LABELS["nominal"]])
    wide = wide.sort_values(SCENARIO_LABELS["do_nothing"])
    return wide.round(1).reset_index(drop=True)


def fill_rate_chart(frame: pd.DataFrame, title: str) -> alt.Chart | None:
    """Dumbbell chart: one horizontal line per item, with a dot for each scenario."""
    if frame.empty:
        return None
    order = (frame[frame["scenario"] == "do_nothing"].sort_values("pct")["id"].tolist()
             or sorted(frame["id"].unique()))
    labels = [SCENARIO_LABELS[k] for k in SCENARIO_ORDER]
    span = frame.groupby("id", as_index=False).agg(lo=("pct", "min"), hi=("pct", "max"))
    line = alt.Chart(span).mark_rule(color="#c9c8c3", strokeWidth=2).encode(
        y=alt.Y("id:N", sort=order, title=None), x=alt.X("lo:Q"), x2="hi:Q")
    points = alt.Chart(frame).mark_circle(size=95, opacity=1).encode(
        y=alt.Y("id:N", sort=order, title=None),
        x=alt.X("pct:Q", scale=alt.Scale(domain=[0, 100]), title="Demand served (%)"),
        color=alt.Color("label:N", scale=alt.Scale(domain=labels,
                                                   range=[SCENARIO_COLORS[k] for k in SCENARIO_ORDER]),
                        legend=alt.Legend(title=None, orient="top", columns=3)),
        tooltip=[alt.Tooltip("id:N", title="Item"), alt.Tooltip("label:N", title="Scenario"),
                 alt.Tooltip("pct:Q", title="Demand served", format=".1f")])
    return (line + points).properties(
        height=max(220, 22 * len(order) + 50), title=alt.TitleParams(text=title, anchor="start",
                                                                     color=INK, fontSize=13)
    ).configure_view(stroke=None)


# ---- over time
def flow_frame(res: dict, scenario: str) -> pd.DataFrame:
    """Per period demand split into served and lost units. Served + lost equals demand."""
    trace = res["scenarios"][scenario]["per_period_mean"]
    demand = np.asarray(trace.get("demand") or [], dtype=float)
    lost = np.asarray(trace.get("lost") or [], dtype=float)
    served = np.maximum(demand - lost, 0.0)
    return pd.DataFrame({"period": np.arange(1, len(demand) + 1), "Demand": demand,
                         "Served": served, "Lost": lost})


def _disruption_band(start: int, end: int) -> alt.Chart:
    """A light band covering the disruption window (periods are shown from 1)."""
    band = pd.DataFrame({"x": [start + 0.5], "x2": [end + 1.5]})
    return alt.Chart(band).mark_rect(color=BAND, opacity=0.12).encode(
        x=alt.X("x:Q"), x2="x2:Q")


def flow_chart(frame: pd.DataFrame, start: int, end: int, unit: str) -> alt.Chart | None:
    """Stacked served + lost area with the total demand as a dashed outline."""
    if frame.empty:
        return None
    x = alt.X("period:Q", title=f"Period ({unit})")
    area = alt.Chart(frame).transform_fold(["Served", "Lost"], as_=["part", "units"]).mark_area(
        opacity=0.85).encode(
        x=x, y=alt.Y("units:Q", stack="zero", title="Units per period"),
        color=alt.Color("part:N", scale=alt.Scale(domain=["Served", "Lost"], range=["#2a78d6", "#e34948"]),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=[alt.Tooltip("period:Q", title="Period"), alt.Tooltip("part:N", title="Part"),
                 alt.Tooltip("units:Q", title="Units", format=",.1f")])
    demand = alt.Chart(frame).mark_line(color=INK, strokeWidth=1.4, strokeDash=[4, 3]).encode(
        x=x, y=alt.Y("Demand:Q"),
        tooltip=[alt.Tooltip("period:Q", title="Period"),
                 alt.Tooltip("Demand:Q", title="Demand", format=",.1f")])
    return (_disruption_band(start, end) + area + demand).properties(height=290)


def refused_frame(res: dict) -> pd.DataFrame:
    """Per-period refused units for the scenarios that had any; empty when nothing was refused."""
    rows = []
    for k in SCENARIO_ORDER:
        values = res["scenarios"][k]["per_period_mean"].get("refused") or []
        if any(float(v) > 1e-9 for v in values):
            for period, value in enumerate(values, start=1):
                rows.append({"period": period, "scenario": k, "label": SCENARIO_LABELS[k],
                             "refused": float(value)})
    return pd.DataFrame(rows, columns=["period", "scenario", "label", "refused"])


def refused_chart(frame: pd.DataFrame, start: int, end: int, unit: str) -> alt.Chart | None:
    """Refused units over time, one line per scenario that refused orders."""
    if frame.empty:
        return None
    labels = [SCENARIO_LABELS[k] for k in SCENARIO_ORDER if k in set(frame["scenario"])]
    lines = alt.Chart(frame).mark_line(strokeWidth=2).encode(
        x=alt.X("period:Q", title=f"Period ({unit})"),
        y=alt.Y("refused:Q", title="Units refused per period"),
        color=alt.Color("label:N", scale=alt.Scale(domain=labels, range=[
            SCENARIO_COLORS[k] for k in SCENARIO_ORDER if k in set(frame["scenario"])]),
            legend=alt.Legend(title=None, orient="top")),
        tooltip=[alt.Tooltip("period:Q", title="Period"), alt.Tooltip("label:N", title="Scenario"),
                 alt.Tooltip("refused:Q", title="Refused units", format=",.1f")])
    return (_disruption_band(start, end) + lines).properties(height=260)


# ---- cost uncertainty
def cost_frame(res: dict) -> pd.DataFrame:
    """Mean total cost and its 5-95% run range per scenario."""
    scenarios = res["scenarios"]
    rows = []
    for k in SCENARIO_ORDER:
        s = scenarios[k]
        lo, hi = s.get("overall_cost_p5_p95") or [s["overall_cost_mean"]] * 2
        rows.append({"scenario": k, "label": SCENARIO_LABELS[k], "cost": s["overall_cost_mean"],
                     "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def cost_chart(frame: pd.DataFrame) -> alt.Chart | None:
    """Horizontal bars (the mean) with a whisker for the 5-95% range of runs."""
    if frame.empty:
        return None
    order = [SCENARIO_LABELS[k] for k in SCENARIO_ORDER]
    lo, hi = float(frame["lo"].min()), float(frame["hi"].max())
    pad = (hi - lo) * 0.12 or hi * 0.05 or 1.0
    scale = alt.Scale(domain=[max(0.0, lo - pad * 0.3), hi + pad], zero=False)
    bars = alt.Chart(frame).mark_bar(size=26, cornerRadius=3, opacity=0.85).encode(
        y=alt.Y("label:N", sort=order, title=None),
        x=alt.X("cost:Q", scale=scale, title="Total cost (USD)", axis=alt.Axis(format="~s")),
        color=alt.Color("label:N", scale=alt.Scale(domain=order,
                                                   range=[SCENARIO_COLORS[k] for k in SCENARIO_ORDER]),
                        legend=None),
        tooltip=[alt.Tooltip("label:N", title="Scenario"),
                 alt.Tooltip("cost:Q", title="Mean cost", format="$,.0f"),
                 alt.Tooltip("lo:Q", title="5th percentile", format="$,.0f"),
                 alt.Tooltip("hi:Q", title="95th percentile", format="$,.0f")])
    whisker = alt.Chart(frame).mark_rule(color=INK, strokeWidth=2).encode(
        y=alt.Y("label:N", sort=order), x=alt.X("lo:Q"), x2="hi:Q")
    text = alt.Chart(frame).mark_text(align="left", dx=7, color=INK, fontSize=11).encode(
        y=alt.Y("label:N", sort=order), x=alt.X("hi:Q"),
        text=alt.Text("cost:Q", format="$,.0f"))
    return (bars + whisker + text).properties(height=190)


# ---- suppliers and orders
def supplier_mix_frame(res: dict, top: int = 10) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Share of units received by supplier, keeping the `top` largest and grouping the rest."""
    scenarios = res["scenarios"]
    largest: dict[str, float] = {}
    for k in SCENARIO_ORDER:
        for supplier, value in (scenarios[k].get("units_received_by_supplier") or {}).items():
            largest[supplier] = max(largest.get(supplier, 0.0), float(value))
    ranked = sorted(largest, key=lambda s: -largest[s])
    kept = set(ranked[:top])
    changed = set(changed_suppliers(res))
    display = lambda s: s + (" *" if s in changed else "")
    order = [display(s) for s in ranked[:top]]
    if len(ranked) > top:
        order.append("Other suppliers")
    rank = {name: i for i, name in enumerate(order)}
    rows = []
    for k in SCENARIO_ORDER:
        received = scenarios[k].get("units_received_by_supplier") or {}
        total = sum(max(float(v), 0.0) for v in received.values()) or 1.0
        for supplier in ranked[:top]:
            value = max(float(received.get(supplier, 0.0)), 0.0)
            name = display(supplier)
            rows.append({"scenario": k, "label": SCENARIO_LABELS[k], "supplier": name,
                         "rank": rank[name], "units": value, "share": 100 * value / total})
        other = sum(max(float(v), 0.0) for s, v in received.items() if s not in kept)
        if other > 0:
            rows.append({"scenario": k, "label": SCENARIO_LABELS[k], "supplier": "Other suppliers",
                         "rank": rank["Other suppliers"], "units": other, "share": 100 * other / total})
    return pd.DataFrame(rows), order, sorted(changed)


def supplier_mix_chart(frame: pd.DataFrame, order: list[str]) -> alt.Chart | None:
    """One stacked bar per scenario, segments sized by each supplier's share of units received."""
    if frame.empty:
        return None
    labels = [SCENARIO_LABELS[k] for k in SCENARIO_ORDER]
    return alt.Chart(frame).mark_bar().encode(
        y=alt.Y("label:N", sort=labels, title=None),
        x=alt.X("share:Q", stack="zero", title="Share of units received (%)",
                scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("supplier:N", sort=order, scale=alt.Scale(scheme="tableau20"),
                        legend=alt.Legend(title=None, orient="bottom", columns=3, symbolLimit=30)),
        order=alt.Order("rank:Q"),
        tooltip=[alt.Tooltip("label:N", title="Scenario"), alt.Tooltip("supplier:N", title="Supplier"),
                 alt.Tooltip("units:Q", title="Units received", format=",.0f"),
                 alt.Tooltip("share:Q", title="Share", format=".1f")]).properties(height=190)


def orders_frame(res: dict, supplier: str) -> pd.DataFrame:
    """Accepted orders per period for one supplier, per scenario (first simulation run only)."""
    orders = res.get("orders_first_run") or {}
    horizon = int(res["size"]["periods"])
    rows = []
    for k in SCENARIO_ORDER:
        by_period: dict[int, float] = {}
        for key, quantity in (orders.get(k) or {}).items():
            name, _, period = key.partition("|")
            if name == supplier:
                try:
                    by_period[int(period)] = by_period.get(int(period), 0.0) + float(quantity)
                except ValueError:
                    continue
        for period in range(horizon):
            rows.append({"period": period + 1, "scenario": k, "label": SCENARIO_LABELS[k],
                         "units": by_period.get(period, 0.0)})
    return pd.DataFrame(rows, columns=["period", "scenario", "label", "units"])


def orders_chart(frame: pd.DataFrame, start: int, end: int, unit: str) -> alt.Chart | None:
    """Order plan over time, one line per scenario."""
    if frame.empty:
        return None
    lines = alt.Chart(frame).mark_line(strokeWidth=2).encode(
        x=alt.X("period:Q", title=f"Period ({unit})"),
        y=alt.Y("units:Q", title=f"Units ordered per {unit}"),
        color=alt.Color("label:N", scale=alt.Scale(domain=[SCENARIO_LABELS[k] for k in SCENARIO_ORDER],
                                                   range=[SCENARIO_COLORS[k] for k in SCENARIO_ORDER]),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=[alt.Tooltip("period:Q", title="Period"), alt.Tooltip("label:N", title="Scenario"),
                 alt.Tooltip("units:Q", title="Units ordered", format=",.1f")])
    return (_disruption_band(start, end) + lines).properties(height=280)


def ordered_vs_received_frame(res: dict) -> pd.DataFrame:
    """Per supplier: accepted orders in run 1 and units received averaged over all runs."""
    orders = res.get("orders_first_run") or {}
    scenarios = res["scenarios"]
    changed = set(changed_suppliers(res))
    suppliers = sorted({s for k in SCENARIO_ORDER
                        for s in (scenarios[k].get("units_received_by_supplier") or {})})
    rows = []
    for supplier in suppliers:
        row = {"Supplier": supplier, "Changed by disruption": supplier in changed}
        for k in SCENARIO_ORDER:
            ordered = sum(float(q) for key, q in (orders.get(k) or {}).items()
                          if key.partition("|")[0] == supplier)
            received = float((scenarios[k].get("units_received_by_supplier") or {}).get(supplier, 0.0))
            row[f"Ordered · {SCENARIO_SHORT[k]} (run 1)"] = ordered
            row[f"Received · {SCENARIO_SHORT[k]}"] = received
        rows.append(row)
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.sort_values(f"Received · {SCENARIO_SHORT['recovery']}", ascending=False)
    return frame.round(1).reset_index(drop=True)
