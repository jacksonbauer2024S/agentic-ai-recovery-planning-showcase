"""Visualize the SupplyGraph dataset (data/SupplyGraph) for understanding.

  python data/visualize_supplygraph.py

Writes data/SupplyGraph/figures/:
  supplygraph_structure.png   products x plants (which plant can make which product), plants -> storage
  supplygraph_timeseries.png  daily sales / production / factory issue / delivery, weekday pattern,
                              top products, weekly sales by product group, daily sales heatmap
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).parent / "SupplyGraph" / "Raw Dataset" / "Homogenoeus"
OUT = Path(__file__).parent / "SupplyGraph" / "figures"
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GROUP_NAMES = {"S": "S", "P": "P", "A": "A", "M": "M", "E": "E"}  # anonymized in the source
BLUES = LinearSegmentedColormap.from_list("blues", ["#f3f7fd", "#86b6ef", "#2a78d6", "#123f78"])


def load():
    groups = pd.read_csv(ROOT / "Nodes/Node Types (Product Group and Subgroup).csv").drop_duplicates("Node")
    ps = pd.read_csv(ROOT / "Nodes/Nodes Type (Plant & Storage).csv").drop_duplicates()
    flows = {}
    for name, file in (("Sales orders", "Sales Order.csv"), ("Production", "Production .csv"),
                       ("Factory issue", "Factory Issue.csv"), ("Delivery to distributors", "Delivery To distributor.csv")):
        df = pd.read_csv(ROOT / "Temporal Data/Unit" / file)
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.set_index("Date")
        if "POP001L12P.1" in df.columns:  # the same product appears twice in the source; add the columns
            df["POP001L12P"] = df["POP001L12P"] + df.pop("POP001L12P.1")
        flows[name] = df
    return groups, ps, flows


def style(ax, title, xlabel="", ylabel="", grid="y"):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, fontsize=10.5, weight="bold", color=INK, loc="left", pad=8)
    ax.set_xlabel(xlabel, fontsize=8.5, color=INK2)
    ax.set_ylabel(ylabel, fontsize=8.5, color=INK2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def structure(groups, ps, flows):
    sales = flows["Sales orders"].sum()
    gmap = groups.set_index("Node")["Group"]
    gtot = sales.groupby(gmap).sum().sort_values(ascending=False)
    gcolor = {g: PALETTE[i] for i, g in enumerate(gtot.index)}
    products = sorted(sales.index, key=lambda p: (list(gtot.index).index(gmap[p]), -sales[p]))
    storage_of = ps.groupby("Plant")["Storage Location"].agg(lambda s: sorted(s.dropna().astype(int)))
    plants = sorted(ps["Plant"].unique(), key=lambda p: (storage_of[p][0], p))
    M = np.zeros((len(products), len(plants)))
    pi, qi = {p: i for i, p in enumerate(products)}, {p: j for j, p in enumerate(plants)}
    for _, r in ps.iterrows():
        if r["Node"] in pi:
            M[pi[r["Node"]], qi[r["Plant"]]] = 1

    fig = plt.figure(figsize=(17, 13), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 3, width_ratios=[0.2, 1, 0.28], height_ratios=[0.09, 1], wspace=0.04, hspace=0.02,
                          left=0.07, right=0.97, top=0.86, bottom=0.08)
    ax = fig.add_subplot(gs[1, 1])
    ax_g = fig.add_subplot(gs[1, 0], sharey=ax)
    ax_s = fig.add_subplot(gs[1, 2], sharey=ax)
    ax_top = fig.add_subplot(gs[0, 1], sharex=ax)

    # matrix: product (row) can be made at plant (column)
    for i, p in enumerate(products):
        js = np.where(M[i] > 0)[0]
        ax.scatter(js, np.full(len(js), i), s=46, marker="s", color=gcolor[gmap[p]], lw=0)
    ax.set_xlim(-0.6, len(plants) - 0.4); ax.set_ylim(len(products) - 0.5, -0.5)
    ax.set_xticks(range(len(plants)), [str(p) for p in plants], rotation=90, fontsize=7.5)
    ax.set_yticks(range(len(products)), products, fontsize=7.2)
    ax.tick_params(axis="y", labelleft=False)
    for j in range(len(plants)):
        ax.axvline(j, color=GRID, lw=0.5, zorder=0)
    for i in range(len(products)):
        ax.axhline(i, color=GRID, lw=0.5, zorder=0)
    style(ax, "", "plant (columns grouped by the storage location they feed)", grid=None)
    # storage-location bands
    prev, start, band = None, 0, 0
    for j, p in enumerate(plants + [None]):
        sl = storage_of[p][0] if p is not None else None
        if sl != prev and prev is not None:
            ax.axvspan(start - 0.5, j - 0.5, color="#f1f0ec" if band % 2 == 0 else SURFACE, zorder=-1)
            band += 1
            ax_top.text((start + j - 1) / 2, 0.15, f"SL {int(prev)}", ha="center", va="bottom", fontsize=7.2,
                        color=INK2, rotation=90 if j - start < 2 else 0)
            ax_top.plot([start - 0.35, j - 0.65], [0.05, 0.05], color=MUTED, lw=1.2)
            start = j
        prev = sl
    ax_top.axis("off"); ax_top.set_ylim(0, 1)
    ax_top.text(-0.6, 0.85, "storage location", fontsize=7.5, color=INK2, style="italic")

    # left: product labels coloured by group
    ax_g.axis("off")
    for i, p in enumerate(products):
        ax_g.add_patch(plt.Rectangle((0.86, i - 0.38), 0.12, 0.76, color=gcolor[gmap[p]], lw=0))
        ax_g.text(0.82, i, p, ha="right", va="center", fontsize=7.2, color=INK)
    ax_g.set_xlim(0, 1)

    # right: total sales per product
    ax_s.barh(range(len(products)), sales[products] / 1e6, color=[gcolor[gmap[p]] for p in products], height=0.7)
    style(ax_s, "", "total sales, Jan–Aug 2023 (million units)", grid="x")
    ax_s.tick_params(axis="y", labelleft=False)
    for i, p in enumerate(products):
        n = int(M[i].sum())
        ax_s.text(sales[p] / 1e6 + 0.02, i, f"{n} plant{'s' if n > 1 else ''}", va="center", fontsize=6.5, color=INK2)

    handles = [plt.Line2D([], [], marker="s", ls="", color=gcolor[g], markersize=8,
                          label=f"group {g} · {sum(gmap[p] == g for p in products)} products · {gtot[g] / gtot.sum():.0%} of sales")
               for g in gtot.index]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.52, 0.005))
    fig.text(0.03, 0.955, "SupplyGraph: which plant can make which product", fontsize=16, weight="bold", color=INK)
    fig.text(0.03, 0.93, f"{len(products)} products (rows, grouped by product group, largest sellers first) × "
             f"{len(plants)} plants (columns). A square means the plant makes that product. Each plant feeds one "
             f"storage location (SL); most storage locations are shared by two plants.", fontsize=9, color=INK2)
    fig.text(0.03, 0.912, "The data does not say how much each plant produced: production is recorded per product only.",
             fontsize=9, color=INK2, style="italic")
    fig.savefig(OUT / "supplygraph_structure.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def timeseries(groups, flows):
    gmap = groups.set_index("Node")["Group"]
    sales = flows["Sales orders"]
    gtot = sales.sum().groupby(gmap).sum().sort_values(ascending=False)
    gcolor = {g: PALETTE[i] for i, g in enumerate(gtot.index)}

    fig = plt.figure(figsize=(17, 14), facecolor=SURFACE)
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.15], hspace=0.5, wspace=0.28,
                          left=0.06, right=0.98, top=0.9, bottom=0.05)

    # 1. four flows, 7-day average
    ax = fig.add_subplot(gs[0, :])
    for k, (name, df) in enumerate(flows.items()):
        s = df.sum(axis=1).rolling(7, center=True, min_periods=4).mean() / 1e3
        ax.plot(s.index, s.values, color=PALETTE[k], lw=2, label=name)
    raw = sales.sum(axis=1) / 1e3
    ax.plot(raw.index, raw.values, color=PALETTE[0], lw=0.6, alpha=0.35, zorder=0)
    style(ax, "Daily flows, all products (7-day average; thin line = raw daily sales orders)", "", "thousand units / day")
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left")
    ax.set_xlim(raw.index.min(), raw.index.max())

    # 2. weekday pattern
    ax = fig.add_subplot(gs[1, 0])
    order = ["Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    by_day = raw.groupby(raw.index.day_name()).mean().reindex(order)
    ax.bar([d[:3] for d in order], by_day.values, color=[PALETTE[0] if d != "Friday" else MUTED for d in order], width=0.65)
    for x, v in enumerate(by_day.values):
        ax.text(x, v + 0.6, f"{v:.0f}", ha="center", fontsize=7.5, color=INK2)
    style(ax, "Average sales by weekday", "", "thousand units / day")
    ax.text(6, by_day.max() * 0.12, "weekend", ha="center", fontsize=7, color=INK2)

    # 3. top products
    ax = fig.add_subplot(gs[1, 1])
    tot = sales.sum().sort_values(ascending=False)
    top = tot.head(12)[::-1]
    ax.barh(range(len(top)), top.values / 1e6, color=[gcolor[gmap[p]] for p in top.index], height=0.65)
    ax.set_yticks(range(len(top)), top.index, fontsize=7.5)
    cum = (tot.cumsum() / tot.sum())
    for y, (p, v) in enumerate(top.items()):
        ax.text(v / 1e6 + 0.02, y, f"{v / tot.sum():.0%}", va="center", fontsize=7, color=INK2)
    style(ax, f"Top 12 of {len(tot)} products by sales", "million units (label = share of all sales)", grid="x")
    ax.text(0.98, 0.04, f"top 3 = {cum.iloc[2]:.0%} of sales\ntop 10 = {cum.iloc[9]:.0%}", transform=ax.transAxes,
            ha="right", fontsize=7.5, color=INK2)

    # 4. weekly sales by group
    ax = fig.add_subplot(gs[1, 2])
    wk = sales.T.groupby(gmap).sum().T.resample("W-SAT").sum() / 1e3
    wk = wk.iloc[1:-1]  # drop partial first/last weeks
    bottom = np.zeros(len(wk))
    for g in gtot.index:
        ax.bar(wk.index, wk[g], bottom=bottom, width=5.5, color=gcolor[g], label=f"group {g}", edgecolor=SURFACE, lw=0.6)
        bottom += wk[g].values
    style(ax, "Weekly sales by product group", "", "thousand units / week")
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper left")
    ax.tick_params(axis="x", rotation=30, labelsize=7)
    ax.set_ylim(0, bottom.max() * 1.25)

    # 5. daily sales heatmap, top 15 products
    ax = fig.add_subplot(gs[2, :])
    top15 = tot.head(15).index
    H = sales[top15].T.values
    Hn = H / np.maximum(H.max(axis=1, keepdims=True), 1)
    ax.imshow(Hn, aspect="auto", cmap=BLUES, interpolation="nearest")
    ax.set_yticks(range(len(top15)), top15, fontsize=7.5)
    ticks = [i for i, d in enumerate(sales.index) if d.day == 1]
    ax.set_xticks(ticks, [sales.index[i].strftime("%b") for i in ticks])
    style(ax, "Daily sales orders of the 15 largest products (each row scaled to its own peak; white = no sales)",
          "2023", grid=None)
    zero = (sales.sum(axis=1) == 0).values
    for i in np.where(zero)[0]:
        ax.axvline(i, color=INK2, lw=0.25, alpha=0.25)

    days = len(sales)
    fig.text(0.03, 0.955, "SupplyGraph: demand and flows over time", fontsize=16, weight="bold", color=INK)
    fig.text(0.03, 0.932, f"{days} days ({sales.index.min():%d %b} – {sales.index.max():%d %b %Y}), {len(tot)} products, "
             f"units. Total sales {tot.sum() / 1e6:.2f}M units; production, factory issue and delivery nearly balance it. "
             f"{int(zero.sum())} days with no sales (Fridays and holidays).", fontsize=9, color=INK2)
    fig.savefig(OUT / "supplygraph_timeseries.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    g, ps, flows = load()
    structure(g, ps, flows)
    timeseries(g, flows)
    print(f"wrote {OUT}/supplygraph_structure.png and supplygraph_timeseries.png")
