"""Visualize the Brunel supply chain logistics dataset (brunel-data.xlsx).

  python data/Brunel/visualize_brunel.py

Writes, next to this script:
  brunel_network.png   plants -> origin ports -> destination port, with the day's order flow
  brunel_overview.png  plants (capacity, load, cost), orders (service, carrier, transit, size), freight rates
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).parent
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"  # validated slots 1-4
LIGHT = "#c9c8c3"


def load() -> dict[str, pd.DataFrame]:
    xl = pd.read_excel(HERE / "brunel-data.xlsx", sheet_name=None)
    for df in xl.values():
        df.columns = [str(c).strip() for c in df.columns]
    xl["FreightRates"]["mode_dsc"] = xl["FreightRates"]["mode_dsc"].str.strip()
    return xl


def style(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, fontsize=10.5, weight="bold", color=INK, loc="left", pad=8)
    ax.set_xlabel(xlabel, fontsize=8.5, color=INK2)
    ax.set_ylabel(ylabel, fontsize=8.5, color=INK2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="x" if ax.get_title() and xlabel else "y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ network
def network(xl: dict) -> None:
    orders, rates, ports = xl["OrderList"], xl["FreightRates"], xl["PlantPorts"]
    cap = xl["WhCapacities"].set_index("Plant ID")["Daily Capacity"]
    plant_orders = orders["Plant Code"].value_counts()
    origin_orders = orders["Origin Port"].value_counts()
    dest = orders["Destination Port"].mode()[0]

    port_list = sorted(set(ports["Port"]) | set(rates["orig_port_cd"]))
    port_list = [p for p in port_list if p != dest] + [dest] if dest in port_list else port_list
    plant_list = sorted(cap.index, key=lambda p: (ports.loc[ports["Plant Code"] == p, "Port"].min(), p))

    fig, ax = plt.subplots(figsize=(15, 10), facecolor=SURFACE)
    ax.set_facecolor(SURFACE); ax.axis("off")
    ax.set_xlim(-0.12, 1.12); ax.set_ylim(-0.06, 1.04)
    xp, xo, xd = 0.08, 0.52, 0.95
    yp = {p: 1 - i / (len(plant_list) - 1) for i, p in enumerate(plant_list)}
    yo = {p: 0.97 - i * 0.94 / (len(port_list) - 1) for i, p in enumerate(port_list)}
    yd = 0.5
    max_orders = plant_orders.max()

    # plant -> port links (all), order flow highlighted
    for _, r in ports.iterrows():
        p, port = r["Plant Code"], r["Port"]
        if p not in yp:
            continue
        n = plant_orders.get(p, 0)
        lw = 0.7 + 9 * n / max_orders if n else 0.7
        ax.plot([xp + 0.03, xo - 0.03], [yp[p], yo[port]], color=BLUE if n else LIGHT, lw=lw,
                solid_capstyle="round", zorder=1, alpha=0.9 if n else 1)

    # port -> destination freight lanes, by mode
    lanes = rates.groupby(["orig_port_cd", "mode_dsc"]).agg(carriers=("Carrier", "nunique"),
                                                            days=("tpt_day_cnt", "median")).reset_index()
    for port in port_list:
        if port == dest:
            continue
        sub = lanes[lanes["orig_port_cd"] == port]
        n_orders = origin_orders.get(port, 0)
        for k, (_, r) in enumerate(sub.iterrows()):
            off = (k - (len(sub) - 1) / 2) * 0.012
            ground = r["mode_dsc"] == "GROUND"
            lw = 0.9 + 9 * n_orders / max_orders if (n_orders and not ground) else 1.2
            ax.plot([xo + 0.035, xd - 0.04], [yo[port] + off, yd + off], color=ORANGE if ground else (BLUE if n_orders else LIGHT),
                    lw=lw, ls=(0, (4, 2)) if ground else "-", zorder=1, solid_capstyle="round")
        if len(sub):
            txt = ", ".join(f"{r['mode_dsc'].lower()} {r['carriers']}c" for _, r in sub.iterrows())
            ax.text(xo + 0.05, yo[port] + 0.017, txt, fontsize=7, color=INK2, zorder=4)

    # nodes
    for p, y in yp.items():
        n = plant_orders.get(p, 0)
        size = 40 + 500 * np.sqrt(cap[p] / cap.max())
        ax.scatter([xp], [y], s=size, color=BLUE if n else "white", edgecolor=BLUE if n else MUTED,
                   lw=1.5, zorder=3)
        ax.text(xp - 0.035, y, f"{p}", ha="right", va="center", fontsize=8, color=INK, weight="bold" if n else "normal")
        ax.text(xp - 0.035, y - 0.018, f"cap {cap[p]:,}/day" + (f" · {n:,} orders" if n else ""),
                ha="right", va="center", fontsize=6.5, color=INK2)
    for port, y in yo.items():
        n = origin_orders.get(port, 0)
        ax.scatter([xo], [y], s=160, marker="s", color=AQUA if port != dest else "white",
                   edgecolor=AQUA, lw=1.5, zorder=3)
        ax.text(xo, y - 0.028, port + (f" · {n:,} orders shipped" if n and port != dest else ""),
                ha="center", va="center", fontsize=7.5, color=INK, weight="bold" if n else "normal")
    ax.scatter([xd], [yd], s=900, marker="o", color=YELLOW, edgecolor=INK2, lw=1.2, zorder=3)
    ax.text(xd, yd - 0.055, f"{dest}\ndestination\n(all {len(orders):,} orders)", ha="center", va="top",
            fontsize=8.5, color=INK, weight="bold")
    crf = (orders["Service Level"] == "CRF").sum()
    ax.text(xo, yo[dest] - 0.06 if dest in yo else 0.0,
            f"{dest} as origin: {crf:,} CRF orders (customer pickup at the destination port)",
            ha="center", fontsize=7.5, color=INK2, style="italic")

    for x, label in ((xp, "Plants / warehouses (19)"), (xo, "Origin ports"), (xd, "Destination")):
        ax.text(x, 1.035, label, ha="center", fontsize=10, weight="bold", color=INK2)
    fig.text(0.03, 0.99, "Brunel supply chain network", fontsize=16, weight="bold", color=INK)
    fig.text(0.03, 0.945, f"Order snapshot of {orders['Order Date'].min():%d %b %Y}: blue = links that carry that "
             "day's orders (width = number of orders); grey = possible links with no orders. Plant marker size = "
             "daily order capacity. Lanes to the destination: solid = air, dashed orange = ground; 'Nc' = carriers "
             "offering it.", fontsize=8.5, color=INK2, wrap=True)
    fig.savefig(HERE / "brunel_network.png", dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ overview
def overview(xl: dict) -> None:
    orders, rates = xl["OrderList"], xl["FreightRates"]
    plants = xl["WhCosts"].merge(xl["WhCapacities"], left_on="WH", right_on="Plant ID")
    plants["orders"] = plants["WH"].map(orders["Plant Code"].value_counts()).fillna(0).astype(int)
    plants["products"] = plants["WH"].map(xl["ProductsPerPlant"].groupby("Plant Code").size()).fillna(0).astype(int)
    plants = plants.sort_values("Daily Capacity", ascending=True)

    fig = plt.figure(figsize=(16, 13), facecolor=SURFACE)
    gs = fig.add_gridspec(3, 3, hspace=0.55, wspace=0.38, left=0.07, right=0.98, top=0.9, bottom=0.05)

    # 1. capacity vs orders
    ax = fig.add_subplot(gs[0:2, 0])
    y = np.arange(len(plants))
    ax.barh(y + 0.2, plants["Daily Capacity"], height=0.38, color=LIGHT, label="daily capacity (orders)")
    ax.barh(y - 0.2, plants["orders"], height=0.38, color=BLUE, label="orders on the snapshot day")
    ax.set_yticks(y, plants["WH"])
    for yi, (c, n) in enumerate(zip(plants["Daily Capacity"], plants["orders"])):
        if n:
            ax.text(n + 80, yi - 0.2, f"{n:,} ({n / c:.0%} of cap)" if c else f"{n:,}", va="center", fontsize=7, color=INK)
    style(ax, "Plant capacity vs. orders received", "orders per day")
    ax.grid(axis="x", color=GRID); ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")

    # 2. warehouse cost per unit
    ax = fig.add_subplot(gs[0, 1])
    pc = plants.sort_values("Cost/unit")
    ax.bar(pc["WH"].str.replace("PLANT", "P"), pc["Cost/unit"], color=[BLUE if n else LIGHT for n in pc["orders"]],
           width=0.7)
    style(ax, "Warehouse cost per unit ($)", "", "$ / unit")
    ax.tick_params(axis="x", rotation=90, labelsize=7)
    ax.text(0.01, 0.95, "blue = plant has orders that day", transform=ax.transAxes, fontsize=7, color=INK2)

    # 3. products per plant
    ax = fig.add_subplot(gs[0, 2])
    pp = plants.sort_values("products")
    ax.bar(pp["WH"].str.replace("PLANT", "P"), pp["products"], color=BLUE, width=0.7)
    style(ax, "Products each plant can make", "", "product IDs")
    ax.tick_params(axis="x", rotation=90, labelsize=7)

    # 4. orders by service level and carrier
    ax = fig.add_subplot(gs[1, 1])
    tab = orders.groupby(["Carrier", "Service Level"]).size().unstack(fill_value=0)
    colors = {"DTD": BLUE, "DTP": ORANGE, "CRF": AQUA}
    bottom = np.zeros(len(tab))
    for svc in [c for c in ("DTP", "DTD", "CRF") if c in tab.columns]:
        ax.bar(tab.index, tab[svc], bottom=bottom, color=colors[svc], width=0.6, label=svc,
               edgecolor=SURFACE, linewidth=1.5)
        bottom += tab[svc].values
    for x, t in enumerate(bottom):
        ax.text(x, t + 80, f"{int(t):,}", ha="center", fontsize=7.5, color=INK2)
    style(ax, "Orders by carrier and service level", "", "orders")
    ax.set_ylim(0, bottom.max() * 1.35)
    ax.legend(frameon=False, fontsize=7.5, title="DTP door-to-port · DTD door-to-door · CRF customer pickup",
              title_fontsize=6.5, loc="upper right")

    # 5. transit days and late shipments
    ax = fig.add_subplot(gs[1, 2])
    tpt = orders["TPT"].value_counts().sort_index()
    late = orders[orders["Ship Late Day count"] > 0]["TPT"].value_counts().reindex(tpt.index, fill_value=0)
    ax.bar(tpt.index, tpt.values - late.values, color=BLUE, width=0.6, label="on time", edgecolor=SURFACE, linewidth=1.5)
    ax.bar(tpt.index, late.values, bottom=tpt.values - late.values, color=ORANGE, width=0.6, label="shipped late",
           edgecolor=SURFACE, linewidth=1.5)
    for x, t in zip(tpt.index, tpt.values):
        ax.text(x, t + 80, f"{t:,}", ha="center", fontsize=7.5, color=INK2)
    style(ax, "Transit time (TPT) of orders", "days in transit", "orders")
    ax.set_ylim(0, tpt.max() * 1.12)
    ax.legend(frameon=False, fontsize=7.5)

    # 6. order size distribution (log)
    ax = fig.add_subplot(gs[2, 0])
    bins = np.logspace(np.log10(orders["Unit quantity"].min()), np.log10(orders["Unit quantity"].max()), 40)
    ax.hist(orders["Unit quantity"], bins=bins, color=BLUE, edgecolor=SURFACE, linewidth=0.8)
    ax.set_xscale("log")
    med = orders["Unit quantity"].median()
    ax.axvline(med, color=INK2, lw=1, ls=(0, (3, 2)))
    ax.text(med * 1.1, ax.get_ylim()[1] * 0.9, f"median {med:,.0f} units", fontsize=7.5, color=INK2)
    style(ax, "Order size (units, log scale)", "units per order", "orders")

    # 7. top customers
    ax = fig.add_subplot(gs[2, 1])
    top = orders["Customer"].value_counts().head(10)[::-1]
    ax.barh(range(len(top)), top.values, color=BLUE, height=0.65)
    ax.set_yticks(range(len(top)), [c if len(c) < 16 else c[:7] + "…" + c[-6:] for c in top.index], fontsize=7)
    for yi, v in enumerate(top.values):
        ax.text(v + 10, yi, f"{v:,}", va="center", fontsize=7, color=INK2)
    style(ax, f"Top 10 of {orders['Customer'].nunique()} customers", "orders")
    ax.grid(axis="x", color=GRID); ax.grid(axis="y", visible=False)

    # 8. freight rate by origin port and mode
    ax = fig.add_subplot(gs[2, 2])
    pts = sorted(rates["orig_port_cd"].unique())
    for i, p in enumerate(pts):
        for mode, color, dx in (("AIR", BLUE, -0.15), ("GROUND", ORANGE, 0.15)):
            r = rates[(rates["orig_port_cd"] == p) & (rates["mode_dsc"] == mode)]["rate"]
            if len(r):
                jitter = np.linspace(-0.08, 0.08, len(r))
                ax.scatter(np.full(len(r), i + dx) + jitter, r, s=9, color=color, alpha=0.55, lw=0,
                           label=mode.lower())  # duplicate labels are merged below
    ax.set_yscale("log")
    ax.set_xticks(range(len(pts)), [p.replace("PORT", "P") for p in pts], fontsize=7.5)
    style(ax, "Freight rate per weight unit, by origin port", "origin port (all lanes go to PORT09)", "rate ($, log)")
    h, l = ax.get_legend_handles_labels()
    seen = {}
    for hh, ll in zip(h, l):
        seen.setdefault(ll, hh)
    ax.legend(seen.values(), seen.keys(), frameon=False, fontsize=7.5, markerscale=2)

    fig.text(0.03, 0.965, "Brunel supply chain dataset: overview", fontsize=16, weight="bold", color=INK)
    fig.text(0.03, 0.945, f"{len(orders):,} orders on {orders['Order Date'].min():%d %b %Y} · "
             f"{orders['Product ID'].nunique()} products · {orders['Customer'].nunique()} customers · "
             f"{len(plants)} plants · {rates['Carrier'].nunique()} carriers · {len(rates):,} freight-rate rows",
             fontsize=9.5, color=INK2)
    fig.savefig(HERE / "brunel_overview.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    xl = load()
    network(xl)
    overview(xl)
    print(f"wrote {HERE / 'brunel_network.png'} and {HERE / 'brunel_overview.png'}")
