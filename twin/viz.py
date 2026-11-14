"""Figure for one twin run (all three scenarios): python -m twin.viz outputs/<dataset>/<disruption>/sim_results.json

HOW TO READ THIS FILE
  `draw()` reads a sim_results.json dict and draws one figure with five panels:
    1. fill rate per scenario          2. total cost per scenario (purchase / holding / penalty)
    3. lost units per period           4. inventory per period
    5. units received from each supplier
  `style()` gives every panel the same look. Running the file directly redraws a saved results file.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                    # draw to files only (no window), works on servers too
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

# Colors: background, main text, secondary text, muted, grid lines
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
# One fixed color per scenario (a colorblind-checked palette), used in every panel
COLORS = {"recovery": "#2a78d6", "do_nothing": "#eb6834", "nominal": "#1baf7a"}   # validated slots 1-3
LABELS = {"nominal": "Nominal", "do_nothing": "Disrupted, no re-plan", "recovery": "Disrupted, re-planned"}
ORDER = ["nominal", "do_nothing", "recovery"]   # left-to-right order of the bars


def style(ax, title, xlabel="", ylabel="", grid="y"):
    """Common panel look: left-aligned bold title, light grid, no top/right frame lines."""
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


def draw(res: dict, out: Path) -> None:
    """Draw the five-panel figure for one sim_results dict and save it as a PNG at `out`."""
    sc = res["scenarios"]
    t = res["disruption_template"]
    size = res["size"]
    # Name of one period for axis labels ("week" for the small level, "day" for medium)
    unit = "week" if size["period_length_days"] == 7 else ("day" if size["period_length_days"] == 1 else "period")
    H = size["periods"]

    fig = plt.figure(figsize=(16, 10.5), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.3, left=0.06, right=0.98, top=0.86, bottom=0.07)

    # 1. fill rate: share of demand served, one bar per scenario
    ax = fig.add_subplot(gs[0, 0])
    vals = [sc[k]["fill_rate_mean"] * 100 for k in ORDER]
    ax.bar(range(3), vals, color=[COLORS[k] for k in ORDER], width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.8, f"{v:.1f}%", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(range(3), [LABELS[k].replace(", ", ",\n") for k in ORDER], fontsize=8)
    ax.set_ylim(0, 110)
    style(ax, "Fill rate (share of demand served)", "", "%")

    # 2. cost breakdown: stacked bars, the three cost parts drawn in decreasing color strength
    ax = fig.add_subplot(gs[0, 1])
    parts = [("purchase_cost_mean", "purchase", 1.0), ("holding_cost_mean", "holding", 0.6),
             ("lost_demand_cost_mean", "lost-sale penalty", 0.3)]
    bottom = np.zeros(3)                 # where the next stacked part starts
    for key, label, alpha in parts:
        v = np.array([sc[k][key] for k in ORDER])
        ax.bar(range(3), v, bottom=bottom, color=[COLORS[k] for k in ORDER], alpha=alpha, width=0.6,
               edgecolor=SURFACE, linewidth=1.5)
        bottom += v
    for i, k in enumerate(ORDER):
        ax.text(i, bottom[i] * 1.02, f"{sc[k]['overall_cost_mean']:,.0f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(range(3), [LABELS[k].replace(", ", ",\n") for k in ORDER], fontsize=8)
    ax.set_ylim(0, bottom.max() * 1.15)
    style(ax, "Total cost", "", "USD")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))   # 8,000,000 not 8e6
    ax.text(0, 1.0, "dark: purchase · mid: holding · light: lost-sale penalty", transform=ax.transAxes,
            fontsize=7.5, color=INK2, va="bottom")

    # 3. lost units per period, with the disruption window shaded
    ax = fig.add_subplot(gs[0, 2])
    x = np.arange(H)
    ax.axvspan(t["start_period"] - 0.5, t["end_period"] + 0.5, color=GRID, alpha=0.6, lw=0)
    ax.text(t["start_period"] - 0.4, 1.0, "disruption", transform=ax.get_xaxis_transform(), fontsize=7.5,
            color=INK2, va="top")
    for k in ORDER:
        ax.plot(x, sc[k]["per_period_mean"]["lost"], color=COLORS[k], lw=2, label=LABELS[k])
    style(ax, f"Lost units per {unit}", unit, "units")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0, 0.93))

    # 4. inventory at the end of each period, summed over all warehouses and products
    ax = fig.add_subplot(gs[1, 0])
    ax.axvspan(t["start_period"] - 0.5, t["end_period"] + 0.5, color=GRID, alpha=0.6, lw=0)
    for k in ORDER:
        ax.plot(x, sc[k]["per_period_mean"]["inventory"], color=COLORS[k], lw=2, label=LABELS[k])
    style(ax, f"Inventory at the end of each {unit} (all warehouses)", unit, "units")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))

    # 5. units received from each supplier: grouped bars, the 14 biggest suppliers at most; suppliers the
    #    scenario changes (named in its world or planner parameter changes) are always included and marked
    ax = fig.add_subplot(gs[1, 1:])
    seen = sorted({s for k in ORDER for s in sc[k]["units_received_by_supplier"]})
    lines = res["model_changes"]["world_parameters"] + res["model_changes"]["planner_parameters"]
    hit = [s for s in seen if any(f"[{s}," in ln or f"[{s}]" in ln for ln in lines)]
    by_volume = sorted(seen, key=lambda s: -max(sc[k]["units_received_by_supplier"].get(s, 0) for k in ORDER))
    top = [s for s in by_volume if s not in hit][:max(0, 14 - len(hit))]
    sup = [s for s in by_volume if s in top or s in hit][:max(14, len(hit))]
    w = 0.27                                        # width of one bar in a group of three
    for j, k in enumerate(ORDER):
        v = [sc[k]["units_received_by_supplier"].get(s, 0) for s in sup]
        ax.bar(np.arange(len(sup)) + (j - 1) * w, v, width=w, color=COLORS[k], label=LABELS[k])
    ax.set_xticks(range(len(sup)), [s + (" (disrupted)" if s in hit else "") for s in sup],
                  fontsize=8, rotation=0 if len(sup) <= 6 else 30, ha="center" if len(sup) <= 6 else "right")
    style(ax, "Units received from each supplier over the horizon"
              + (" (top 14)" if size["suppliers"] > 14 else ""), "", "units")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))

    # Title and two explanatory lines at the top of the figure
    fig.text(0.03, 0.955, f"Digital twin: {res['disruption_name']} ({res['dataset']} level)", fontsize=16,
             weight="bold", color=INK)
    fig.text(0.03, 0.925, f"{size['products']} products · {size['suppliers']} suppliers · {size['warehouses']} "
             f"warehouses · {size['routes']} routes · {H} {unit}s · {sc['nominal']['runs']} simulation runs "
             f"(mean shown). {t['description']}", fontsize=9, color=INK2)
    fig.text(0.03, 0.902, "Nominal and 're-planned' re-optimize every period from the simulated state; 're-planned' "
             f"uses the edited model from period {t.get('known_from_period', t['start_period'])}. 'No re-plan' keeps the nominal "
             "plan's orders; the real suppliers confirm only what they can.",
             fontsize=9, color=INK2, style="italic")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)       # free memory (matters when many figures are drawn in one process)


if __name__ == "__main__":
    # Redraw a saved results file: python -m twin.viz outputs/small/taiwan_capacity_loss/sim_results.json
    p = Path(sys.argv[1])
    draw(json.loads(p.read_text()), p.with_name("twin_results.png"))
    print(f"wrote {p.with_name('twin_results.png')}")
