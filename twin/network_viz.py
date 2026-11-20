"""Picture of one dataset's Network: python -m twin.network_viz datasets/small [datasets/... ...]

HOW TO READ THIS FILE
  `draw_network()` loads a dataset through schema.load_dataset (so it shows exactly what the twin sees)
  and draws one figure with two panels, saved as datasets/<name>/network.png:
    1. who can supply what to whom: suppliers -> products (offers) -> warehouses (demand), three columns.
       Supplier size = shared capacity (or sum of its offer capacities), product and warehouse size =
       mean demand per period. Offer line width = offer capacity; demand line width = mean demand.
    2. lanes: lead time (periods) of every supplier -> warehouse lane, as a matrix.
  Column order is chosen by a few barycenter sweeps so that lines cross as little as possible.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .schema import Network, load_dataset  # noqa: E402
from .viz import GRID, INK, INK2, MUTED, SURFACE  # noqa: E402

# One color per node type (validated categorical slots 1-3, same as twin/viz.py)
C_SUP, C_PROD, C_WH = "#2a78d6", "#eb6834", "#1baf7a"
LEAD_CMAP = LinearSegmentedColormap.from_list("lead", ["#e8f0fb", "#2a78d6", "#0d3a75"])   # one hue, light -> dark


def _order(left: list[str], right: list[str], edges: list[tuple[str, str]]) -> list[str]:
    """Sort `right` by the mean position of its neighbours in `left` (barycenter heuristic)."""
    pos = {n: i for i, n in enumerate(left)}
    nb = defaultdict(list)
    for a, b in edges:
        if a in pos:
            nb[b].append(pos[a])
    return sorted(right, key=lambda n: (np.mean(nb[n]) if nb[n] else 1e9, n))


def _scale(values: dict[str, float], lo: float, hi: float) -> dict[str, float]:
    """Map values to [lo, hi] by square root (areas and widths read better than linear)."""
    v = {k: max(x, 0.0) ** 0.5 for k, x in values.items()}
    top = max(v.values()) if v and max(v.values()) > 0 else 1.0
    return {k: lo + (hi - lo) * x / top for k, x in v.items()}


def draw_network(net: Network, out: Path) -> None:
    pairs = set(net.demand_pairs())
    used_p = {p for (_, p) in pairs}
    sups = sorted(net.suppliers)
    prods = sorted(p for p in net.products if p in used_p)
    whs = sorted(net.warehouses)
    offers = [(s, p) for (s, p) in net.offers if p in used_p]
    dem = [(p, w) for (w, p) in pairs]

    # barycenter sweeps: products by suppliers, warehouses by products, suppliers by products, repeat
    for _ in range(4):
        prods = _order(sups, prods, offers)
        whs = _order(prods, whs, dem)
        sups = _order(prods, sups, [(p, s) for (s, p) in offers])
        prods = _order(whs, prods, [(w, p) for (p, w) in dem])

    # sizes
    sup_cap = {}
    for s in sups:
        t = net.suppliers[s]["total_capacity"]
        caps = [o["capacity"] for (s2, _), o in net.offers.items() if s2 == s and o["capacity"] is not None]
        sup_cap[s] = t if t is not None else (sum(caps) if caps else 0.0)
    prod_dem = defaultdict(float)
    wh_dem = defaultdict(float)
    for (w, p) in pairs:
        prod_dem[p] += net.demand[(w, p)]["mean"]
        wh_dem[w] += net.demand[(w, p)]["mean"]
    n_max = max(len(sups), len(prods), len(whs))
    big = 520 if n_max <= 5 else 260 if n_max <= 20 else 150
    s_size = _scale(sup_cap, big * 0.25, big)
    w_size = _scale(dict(wh_dem), big * 0.25, big)
    o_cap = {k: (net.offers[k]["capacity"] or 0.0) for k in offers}
    o_w = _scale(o_cap, 0.6, 3.0) if any(o_cap.values()) else {k: 1.0 for k in offers}
    d_w = _scale({(p, w): net.demand[(w, p)]["mean"] for (p, w) in dem}, 0.6, 3.0)

    def ys(nodes):  # spread evenly on [0, 1], top to bottom
        return {n: (1 - i / (len(nodes) - 1)) if len(nodes) > 1 else 0.5 for i, n in enumerate(nodes)}
    ys_s, ys_p, ys_w = ys(sups), ys(prods), ys(whs)
    X = (0.0, 1.0, 2.0)

    height = max(5.5, 0.24 * n_max + 2.2)
    fig = plt.figure(figsize=(17, height), facecolor=SURFACE)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1], wspace=0.22, left=0.04, right=0.97,
                          top=1 - 0.95 / height, bottom=0.65 / height)
    ax = fig.add_subplot(gs[0])
    ax.set_facecolor(SURFACE)
    alpha = 0.55 if len(offers) + len(dem) < 60 else 0.28
    for (s, p) in offers:
        ax.plot(X[:2], [ys_s[s], ys_p[p]], color=C_SUP, lw=o_w[(s, p)], alpha=alpha, solid_capstyle="round", zorder=1)
    for (p, w) in dem:
        ax.plot(X[1:], [ys_p[p], ys_w[w]], color=C_WH, lw=d_w[(p, w)], alpha=alpha, solid_capstyle="round", zorder=1)
    for nodes, yv, size, x, col in ((sups, ys_s, s_size, X[0], C_SUP), (whs, ys_w, w_size, X[2], C_WH)):
        ax.scatter([x] * len(nodes), [yv[n] for n in nodes], s=[size[n] for n in nodes], color=col,
                   edgecolor=SURFACE, linewidth=2, zorder=3)   # 2px surface ring where nodes overlap lines
    fs = 8.5 if n_max <= 20 else 6.8
    for s in sups:
        name = net.suppliers[s]["name"]
        parts = [s] + ([name] if name and name != s else []) + ([f"cap {sup_cap[s]:,.0f}"] if sup_cap[s] else [])
        ax.text(X[0] - 0.06, ys_s[s], "  ".join(parts), ha="right", va="center", fontsize=fs, color=INK)
    # products are drawn as labelled pills (orange outline) instead of dots, so the label never hides the node
    for p in prods:
        name = net.products[p]["name"]
        txt = f"{p} {name}\n{prod_dem[p]:,.0f}/period" if n_max <= 5 and name != p else p
        ax.text(X[1], ys_p[p], txt, ha="center", va="center", fontsize=fs * 0.9, color=INK, zorder=4,
                bbox=dict(boxstyle="round,pad=0.3", fc=SURFACE, ec=C_PROD, lw=1.6))
    for w in whs:
        ax.text(X[2] + 0.06, ys_w[w], f"{w}  {wh_dem[w]:,.0f}/period" if wh_dem[w] else w,
                ha="left", va="center", fontsize=fs, color=INK)
    top = 1.10 if n_max <= 5 else 1.045                  # column headers sit above the first row
    for x, label, col in ((X[0], "Suppliers", C_SUP), (X[1], "Products", C_PROD), (X[2], "Warehouses / demand points", C_WH)):
        ax.text(x, top + 0.015, label, ha="center", va="bottom", fontsize=10, weight="bold", color=INK)
        ax.plot([x - 0.18, x + 0.18], [top, top], color=col, lw=3, solid_capstyle="round")
    ax.set_xlim(-0.75, 2.75)
    ax.set_ylim(-0.05, top + 0.075)
    ax.axis("off")
    ax.set_title("Who can supply what to whom", fontsize=10.5, weight="bold", color=INK, loc="left", pad=8)
    ax.text(0.0, -0.035, "line width: offer capacity (left) and mean demand (right)  ·  dot size: supplier capacity, warehouse demand",
            transform=ax.transAxes, fontsize=8, color=MUTED)

    # ---- lane matrix
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor(SURFACE)
    lead = np.full((len(sups), len(whs)), np.nan)
    for (s, w), ln in net.lanes.items():
        if s in sups and w in whs:
            lead[sups.index(s), whs.index(w)] = ln["lead"]
    im = ax2.imshow(lead, cmap=LEAD_CMAP, aspect="auto", vmin=0, vmax=np.nanmax(lead))
    ax2.set_xticks(range(len(whs)), whs, rotation=60 if len(whs) > 4 else 0, ha="right" if len(whs) > 4 else "center",
                   fontsize=fs, color=INK2)
    ax2.set_yticks(range(len(sups)), sups, fontsize=fs, color=INK2)
    for sp in ax2.spines.values():
        sp.set_visible(False)
    ax2.tick_params(length=0)
    ax2.set_xticks(np.arange(len(whs) + 1) - 0.5, minor=True)
    ax2.set_yticks(np.arange(len(sups) + 1) - 0.5, minor=True)
    ax2.grid(which="minor", color=SURFACE, linewidth=2)     # 2px surface gap between cells
    ax2.tick_params(which="minor", length=0)
    vmax = np.nanmax(lead)
    for i in range(len(sups)):
        for j in range(len(whs)):
            if not np.isnan(lead[i, j]):
                ln = net.lanes[(sups[i], whs[j])]
                txt = f"{ln['lead']:.0f}" if len(sups) * len(whs) > 60 else f"{ln['lead']:.0f}\n${ln['transport']:.2f}"
                ax2.text(j, i, txt, ha="center", va="center", fontsize=fs * 0.85,
                         color=SURFACE if lead[i, j] > 0.55 * vmax else INK)
    unit = "weeks" if net.period_days == 7 else "days" if net.period_days == 1 else "periods"
    extra = " (and transport $/unit)" if len(sups) * len(whs) <= 60 else ""
    ax2.set_title(f"Lanes: lead time in {unit}{extra}", fontsize=10.5, weight="bold", color=INK, loc="left", pad=8)
    cb = fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, colors=INK2, length=0)

    n_routes = len(net.routes())
    fig.suptitle(f"{net.name}: {len(sups)} suppliers · {len(prods)} products with demand · {len(whs)} warehouses · "
                 f"{len(net.offers)} offers · {len(net.lanes)} lanes · {n_routes} routes · "
                 f"{len(net.periods)} {'weekly' if net.period_days == 7 else 'daily' if net.period_days == 1 else ''} periods",
                 x=0.04, y=1 - 0.25 / height, ha="left", va="top", fontsize=12, weight="bold", color=INK)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    for d in sys.argv[1:] or [str(p) for p in sorted(Path("datasets").iterdir()) if p.is_dir()]:
        net = load_dataset(d)
        out = Path(d) / "network.png"
        draw_network(net, out)
        print(f"-> {out}")


if __name__ == "__main__":
    main()
