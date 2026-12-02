"""Views of a dataset for the Streamlit app: data tables and the network picture.

HOW TO READ THIS FILE
  data_tables(net)                 the dataset as plain-language tables (one per CSV file), for the data tab
  filter_table(df, ...)            keep the rows of one table that match the chosen suppliers / products /
                                   customers and a free-text search (columns a table does not have are ignored)
  apply_column_filters(df, f)      per-column filters chosen in a table's "Columns" panel: a numeric range, a
                                   list of values, or a text match
  network_frames(net, ...)         the network as two tables: nodes (suppliers left, customers/warehouses right)
                                   and edges (one per lane in use), filtered by products, suppliers, customers,
                                   lead time, or "changed suppliers only"
  network_chart(nodes, edges)      an Altair chart of those tables: node size = capacity or demand, line colour =
                                   lead time, highlighted suppliers (changed by the current draft) in red
  changed_suppliers(changes, net)  supplier IDs named in the check's change lines (to highlight them)
No Streamlit calls here, so the functions can be tested on their own.
"""
from __future__ import annotations

import re

import altair as alt
import pandas as pd

from twin.schema import Network

ALL = "All products"
SUPPLIER_COLOR, CUSTOMER_COLOR, HIGHLIGHT = "#2a78d6", "#1baf7a", "#e34948"


def _unit(net: Network) -> str:
    return {1: "day", 7: "week"}.get(int(net.period_days), f"{net.period_days:g}-day period")


def data_tables(net: Network) -> dict[str, pd.DataFrame]:
    """One plain-language table per data file."""
    u = _unit(net)
    makers: dict[str, list[str]] = {}
    for (s, p) in net.offers:
        makers.setdefault(p, []).append(s)
    demand_by_p: dict[str, float] = {}
    for (w, p), d in net.demand.items():
        demand_by_p[p] = demand_by_p.get(p, 0.0) + d["mean"]
    return {
        "Suppliers": pd.DataFrame([{"Supplier": s, "Name": d["name"], "Country": d["country"], "Region": d["region"],
                                    f"Total capacity per {u}": d["total_capacity"],
                                    "Products offered": sum(1 for (s2, _) in net.offers if s2 == s)}
                                   for s, d in net.suppliers.items()]),
        "Products": pd.DataFrame([{"Product": p, "Name": d["name"], "Unit": d["unit"],
                                   f"Mean demand per {u}": round(demand_by_p.get(p, 0.0), 2),
                                   f"Holding cost per unit per {u}": d["holding"],
                                   "Lost-sale penalty per unit": d["penalty"],
                                   "Made by": ", ".join(makers.get(p, []))}
                                  for p, d in net.products.items()]),
        "Supplier offers": pd.DataFrame([{"Supplier": s, "Product": p, "Unit price": o["price"],
                                          f"Capacity per {u}": o["capacity"]}
                                         for (s, p), o in net.offers.items()]),
        "Lanes": pd.DataFrame([{"From supplier": s, "To": w, f"Lead time ({u}s)": ln["lead"],
                                "Transport cost per unit": ln["transport"]}
                               for (s, w), ln in net.lanes.items()]),
        "Demand": pd.DataFrame([{"Customer / warehouse": w, "Product": p, f"Mean per {u}": d["mean"],
                                 f"Std. dev. per {u}": d["sd"]}
                                for (w, p), d in net.demand.items()]),
        "Customers / warehouses": pd.DataFrame([{"Customer / warehouse": w, "Name": d["name"], "Region": d["region"],
                                                 "Storage capacity": d["capacity"]}
                                                for w, d in net.warehouses.items()]),
        "Starting stock": pd.DataFrame([{"Customer / warehouse": w, "Product": p, "Units at the start": q}
                                        for (w, p), q in net.initial_inventory.items()]),
    }


# Which column of a table holds supplier, product or customer IDs (tables lacking one are not filtered on it).
SUPPLIER_COLS, PRODUCT_COLS, CUSTOMER_COLS = ("Supplier", "From supplier"), ("Product",), ("To", "Customer / warehouse")


def filter_table(df: pd.DataFrame, suppliers=None, products=None, customers=None, search: str = "") -> pd.DataFrame:
    """Rows matching every active filter. Empty or None filters keep everything."""
    keep = pd.Series(True, index=df.index)
    for chosen, cols in ((suppliers, SUPPLIER_COLS), (products, PRODUCT_COLS), (customers, CUSTOMER_COLS)):
        col = next((c for c in cols if c in df.columns), None)
        if chosen and col:
            keep &= df[col].astype(str).isin(set(chosen))
    if search.strip():
        q = search.strip().lower()
        keep &= df.astype(str).apply(lambda col: col.str.lower().str.contains(q, regex=False)).any(axis=1)
    return df[keep]


def is_number_column(s: pd.Series) -> bool:
    """True for numeric columns that have at least one value (booleans are treated as text)."""
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and s.notna().any()


def apply_column_filters(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """Rows matching every column filter. A filter is, per column:
      (low, high, keep_empty)  numeric range, inclusive; keep_empty keeps rows with no value (e.g. no capacity limit)
      [values]                 the column's value (as text) is one of these
      "text"                   the column contains this text (case-insensitive)
    Empty filters keep everything; columns the table does not have are ignored."""
    keep = pd.Series(True, index=df.index)
    for col, f in filters.items():
        if col not in df.columns or f in (None, "", [], ()):
            continue
        s = df[col]
        if isinstance(f, tuple):
            lo, hi, keep_empty = f
            num = pd.to_numeric(s, errors="coerce")
            keep &= num.between(lo, hi) | (num.isna() if keep_empty else False)
        elif isinstance(f, (list, set)):
            keep &= s.astype(str).isin({str(v) for v in f})
        else:
            keep &= s.astype(str).str.lower().str.contains(str(f).strip().lower(), regex=False)
    return df[keep]


def settings_table(net: Network) -> pd.DataFrame:
    p, u = net.params, _unit(net)
    sim = p.get("simulation", {})
    rows = [("Length of one period", f"{net.period_days:g} day(s) ({u})"),
            ("Planning horizon", f"{p['horizon_periods']} {u}s"),
            ("Planner looks ahead", f"{p['lookahead_periods']} {u}s"),
            ("Planning buffer", f"mean demand + {p.get('planning_safety_factor', 0):g} × std. dev."),
            ("Simulation runs per scenario", sim.get("runs", "")),
            ("Currency", p.get("currency", ""))]
    return pd.DataFrame(rows, columns=["Setting", "Value"])


def changed_suppliers(changes: dict | None, net: Network) -> set[str]:
    """Supplier IDs that appear in the check's change lines, e.g. 'offer_capacity[PLANT03,F01] ...'."""
    if not changes:
        return set()
    lines = changes.get("world_parameters", []) + changes.get("planner_parameters", [])
    out = set()
    for ln in lines:
        m = re.match(r"^[^\[]+\[([^\]]*)\]", ln)
        if m:
            out |= {k for k in m.group(1).split(",") if k in net.suppliers}
    return out


def _spread(ids: list[str]) -> dict[str, float]:
    """Evenly spaced y positions from top (1) to bottom (0)."""
    n = len(ids)
    return {i: (1 - k / (n - 1)) if n > 1 else 0.5 for k, i in enumerate(ids)}


def network_frames(net: Network, products=None, highlight: set[str] | None = None, suppliers=None,
                   customers=None, lead_range: tuple[int, int] | None = None, changed_only: bool = False):
    """(nodes, edges) for the chart. A route exists when a supplier offers a product, has a lane to the customer,
    and the customer needs the product. Filters (None or empty = no filter):
      products / suppliers / customers   keep routes of these IDs (a single product ID is accepted too)
      lead_range                         keep lanes whose lead time is in [lo, hi]
      changed_only                       keep only suppliers in `highlight`"""
    highlight = highlight or set()
    if isinstance(products, str):
        products = None if products == ALL else {products}
    one = next(iter(products)) if products and len(products) == 1 else None
    routes = [(s, p, w) for s, p, w in net.routes()
              if (not products or p in products) and (not suppliers or s in suppliers)
              and (not customers or w in customers)
              and (lead_range is None or lead_range[0] <= net.lanes[(s, w)]["lead"] <= lead_range[1])
              and (not changed_only or s in highlight)]
    lanes = sorted({(s, w) for s, _, w in routes})
    sups = sorted({s for s, _ in lanes}, key=lambda s: -(net.suppliers[s]["total_capacity"] or 0))
    custs = sorted({w for _, w in lanes})
    ys, yc = _spread(sups), _spread(custs)
    u = _unit(net)
    chosen = {p for _, p, _ in routes}

    def cap(s):
        if one is not None and net.offers[(s, one)]["capacity"] is not None:
            return net.offers[(s, one)]["capacity"]
        return net.suppliers[s]["total_capacity"]

    dem = {w: sum(d["mean"] for (w2, p), d in net.demand.items() if w2 == w and p in chosen) for w in custs}
    nodes = pd.DataFrame(
        [{"id": s, "x": 0.0, "y": ys[s], "kind": "Supplier", "size": cap(s) or 0.0,
          "detail": f"capacity {cap(s):,.0f} per {u}" if cap(s) is not None else "no capacity limit",
          "changed": s in highlight, "label": s + (" (changed)" if s in highlight else "")} for s in sups]
        + [{"id": w, "x": 1.0, "y": yc[w], "kind": "Customer / warehouse", "size": dem[w],
            "detail": f"mean demand {dem[w]:,.1f} per {u}", "changed": False, "label": w} for w in custs],
        columns=["id", "x", "y", "kind", "size", "detail", "changed", "label"])
    prods = {}
    for s, p, w in routes:
        prods.setdefault((s, w), []).append(p)
    edges = pd.DataFrame([{"supplier": s, "customer": w, "x": 0.0, "y": ys[s], "x2": 1.0, "y2": yc[w],
                           "lead": net.lanes[(s, w)]["lead"], "transport": net.lanes[(s, w)]["transport"],
                           "products": ", ".join(prods[(s, w)][:8]) + (" ..." if len(prods[(s, w)]) > 8 else ""),
                           "changed": s in highlight}
                          for s, w in lanes],
                         columns=["supplier", "customer", "x", "y", "x2", "y2", "lead", "transport", "products",
                                  "changed"])
    return nodes, edges


def network_chart(nodes: pd.DataFrame, edges: pd.DataFrame, unit: str = "day") -> alt.Chart:
    """Suppliers on the left, customers / warehouses on the right, one line per route."""
    height = max(320, 22 * max((nodes["kind"] == "Supplier").sum(), (nodes["kind"] != "Supplier").sum()))
    x = alt.X("x:Q", axis=None, scale=alt.Scale(domain=[-0.35, 1.35]))
    y = alt.Y("y:Q", axis=None, scale=alt.Scale(domain=[-0.05, 1.05]))
    lines = alt.Chart(edges).mark_rule(opacity=0.55).encode(
        x=x, y=y, x2="x2:Q", y2="y2:Q",
        color=alt.Color("lead:Q", title=f"Lead time ({unit}s)", scale=alt.Scale(scheme="viridis", reverse=True)),
        strokeWidth=alt.condition("datum.changed", alt.value(2.5), alt.value(1.0)),
        tooltip=[alt.Tooltip("supplier:N", title="From"), alt.Tooltip("customer:N", title="To"),
                 alt.Tooltip("lead:Q", title=f"Lead time ({unit}s)"),
                 alt.Tooltip("transport:Q", title="Transport cost per unit", format=",.2f"),
                 alt.Tooltip("products:N", title="Products on this lane")])
    color = alt.condition("datum.changed", alt.value(HIGHLIGHT),
                          alt.Color("kind:N", title="", scale=alt.Scale(domain=["Supplier", "Customer / warehouse"],
                                                                         range=[SUPPLIER_COLOR, CUSTOMER_COLOR])))
    points = alt.Chart(nodes).mark_circle(opacity=0.95, stroke="white", strokeWidth=1).encode(
        x=x, y=y, color=color,
        size=alt.Size("size:Q", title="Capacity / demand", scale=alt.Scale(range=[60, 900]), legend=None),
        tooltip=[alt.Tooltip("id:N", title="ID"), alt.Tooltip("kind:N", title="Type"),
                 alt.Tooltip("detail:N", title="Size")])
    left = alt.Chart(nodes[nodes["kind"] == "Supplier"]).mark_text(align="right", dx=-14, fontSize=11).encode(
        x=x, y=y, text="label:N", color=alt.condition("datum.changed", alt.value(HIGHLIGHT), alt.value("#333")))
    right = alt.Chart(nodes[nodes["kind"] != "Supplier"]).mark_text(align="left", dx=14, fontSize=11).encode(
        x=x, y=y, text="label:N")
    return (lines + points + left + right).properties(height=int(height)).configure_view(stroke=None)
