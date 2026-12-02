"""Lost demand of each mode as a percentage of the nominal (baseline) lost demand, per entry.

  .venv/bin/python agent-eval/plot_lost_demand.py      (from digital_twin/) -> agent-eval/figures/lost_demand_vs_nominal.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures" / "lost_demand_vs_nominal.png"

# reference palette, categorical slots 1-3 (pass all-pairs CVD checks); text in neutral inks
SURFACE, TEXT, TEXT2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
SERIES = [("do_nothing", "Do nothing", "#257de0"),
          ("agent", "Agent (plan from day 1)", "#f47230"),
          ("human", "Human team (same plan from day 5)", "#00b894")]
NAMES = {"0001": "Capacity −50%", "0002": "Fire outage", "0003": "Product line stop", "0004": "Escalating strike",
         "0005": "Lead time +3", "0006": "Dock congestion", "0007": "Lane closure", "0008": "Regional closure",
         "0009": "Price +25%", "0010": "Demand +50%", "0011": "Sourcing cap", "0012": "Dual sourcing",
         "0013": "Daily budget", "0014": "Emergency supplier", "0015": "New offer"}


def main() -> None:
    rows = []
    for f in sorted(HERE.glob("medium-supplygraph/*/evaluation.json")):
        r = json.loads(f.read_text())
        num = r["entry"].split("-")[2].split("_")[0]
        s = r["summary"]
        base = s["baseline"]["lost_units"]["mean"]
        label = f"{num}  {NAMES[num]} ({r['classes'][0]})" + ("  *" if not r["delivered_by_system"] else "")
        rows.append((label, {m: 100 * s[m]["lost_units"]["mean"] / base for m, _, _ in SERIES}))
    rows.reverse()                                    # 0001 at the top

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(10, 7.6), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    offsets = [0.22, 0.0, -0.22]                     # dodge the three series within each row so equal values stay visible
    for i, (label, vals) in enumerate(rows):
        ax.plot([min(vals.values()), max(vals.values())], [i, i], color=GRID, lw=2, zorder=1, solid_capstyle="round")
    for (m, name, color), off in zip(SERIES, offsets):
        ax.scatter([v[m] for _, v in rows], [i + off for i in range(len(rows))], s=46, color=color,
                   edgecolor=SURFACE, linewidth=1.5, zorder=3, label=name)
    ax.axvline(100, color=TEXT2, lw=1, ls=(0, (3, 3)), zorder=0)
    ax.text(100, len(rows) - 0.35, "nominal = 100%", color=TEXT2, fontsize=8.5, ha="center", va="bottom")

    ax.set_yticks(range(len(rows)), [l for l, _ in rows], color=TEXT)
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.set_xlim(60, 240)
    ax.set_xticks(range(60, 241, 20), [f"{x}%" for x in range(60, 241, 20)], color=TEXT2)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0)
    ax.set_xlabel("Lost demand, % of the nominal scenario's lost demand (mean of 10 seeds)", color=TEXT2)

    fig.suptitle("Lost demand relative to nominal, by disruption and response", x=0.015, ha="left",
                 fontsize=13, fontweight="bold", color=TEXT, y=0.985)
    fig.text(0.015, 0.935, "medium-supplygraph · scored in the hidden true world · nominal loses 146,679 units "
             "(7.3% of demand) without any disruption", fontsize=9, color=TEXT2)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=9,
              labelcolor=TEXT, handletextpad=0.3, columnspacing=1.4, borderaxespad=0.4)
    fig.text(0.015, 0.012,
             "* 0015 was not delivered: the relaxation guard blocked the (correct) draft; points show what it would have done.\n"
             "Class 9 (0011–0013): do nothing keeps the old plan and breaks the rule; agent and human team place no orders "
             "until their plan is ready (1 day vs 5 days) and never break it.\n"
             "0010: demand itself rises 50% for the S group, so lost units rise with it.",
             fontsize=8, color=TEXT2, va="bottom")
    fig.subplots_adjust(left=0.27, right=0.97, top=0.86, bottom=0.17)
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, facecolor=SURFACE)
    print(OUT)


if __name__ == "__main__":
    main()
