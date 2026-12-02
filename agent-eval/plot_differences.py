"""Differences in lost demand across approaches, per entry. Two panels with the entries as shared rows:

  left   each response vs do nothing: (lost - do-nothing lost) as % of the nominal lost demand (mean of 10 seeds)
  right  human team - agent, paired per seed (common random numbers): mean and 90% confidence interval

  .venv/bin/python agent-eval/plot_differences.py      (from digital_twin/) -> agent-eval/figures/lost_demand_differences.png
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402

from plot_lost_demand import NAMES                    # noqa: E402  (same row names as the first figure)

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures" / "lost_demand_differences.png"
SURFACE, TEXT, TEXT2, GRID, BAND = "#ffffff", "#191919", "#666666", "#e6e6e6", "#f5f5f5"
AGENT, HUMAN, ORACLE = "#f47230", "#00b894", "#8c8c8c"     # same entity colours as lost_demand_vs_nominal.png
T90 = 1.833                                               # t quantile, 9 degrees of freedom, two-sided 90%
RIGHT_LIM = 5.0


def load() -> list[dict]:
    rows = []
    for f in sorted(HERE.glob("medium-supplygraph/*/evaluation.json")):
        r = json.loads(f.read_text())
        num = r["entry"].split("-")[2].split("_")[0]
        p, s = r["per_seed"], r["summary"]
        base = s["baseline"]["lost_units"]["mean"]
        pct = lambda v: 100 * v / base
        dn = s["do_nothing"]["lost_units"]["mean"]
        gap = [pct(h["lost_units"] - a["lost_units"]) for a, h in zip(p["agent"], p["human"])]
        rows.append({
            "label": f"{num}  {NAMES[num]} ({r['classes'][0]})" + ("  *" if not r["delivered_by_system"] else ""),
            "rule": r["classes"][0].startswith("9."),
            "vs_dn": {m: pct(s[m]["lost_units"]["mean"] - dn) for m in ("oracle", "agent", "human")},
            "gap": st.mean(gap), "ci": T90 * st.stdev(gap) / len(gap) ** 0.5,
        })
    return rows[::-1]                                     # 0001 at the top


def main() -> None:
    rows = load()
    n = len(rows)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 7.8), dpi=200, sharey=True,
                                 gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.08})
    fig.patch.set_facecolor(SURFACE)
    for ax in (a1, a2):
        ax.set_facecolor(SURFACE)
        for i, r in enumerate(rows):                      # light band behind the rule entries
            if r["rule"]:
                ax.axhspan(i - 0.5, i + 0.5, color=BAND, zorder=0, lw=0)
        ax.axvline(0, color=TEXT2, lw=1, zorder=1)
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(axis="both", length=0, colors=TEXT2)

    # left: each response vs do nothing
    offsets = {"oracle": 0.22, "agent": 0.0, "human": -0.22}
    for i, r in enumerate(rows):
        v = r["vs_dn"]
        a1.plot([0, min(v.values())], [i, i], color=GRID, lw=2, zorder=1)
        a1.plot([0, max(v.values())], [i, i], color=GRID, lw=2, zorder=1)
    for m, name, color, face in (("oracle", "Oracle (true model, day 0)", ORACLE, SURFACE),
                                 ("agent", "Agent (plan from day 1)", AGENT, AGENT),
                                 ("human", "Human team (same plan, day 5)", HUMAN, HUMAN)):
        a1.scatter([r["vs_dn"][m] for r in rows], [i + offsets[m] for i in range(n)], s=46, color=face,
                   edgecolor=color if face == SURFACE else SURFACE, linewidth=1.6, zorder=3, label=name)
    a1.set_xlim(-36, 136)
    a1.set_xticks(range(-20, 131, 20), [f"{x:+d}" if x else "0" for x in range(-20, 131, 20)])
    a1.set_xlabel("Lost demand vs do nothing (points of nominal lost demand)\n← fewer units lost      more units lost →",
                  color=TEXT2)
    a1.set_title("Each response compared with doing nothing", loc="left", color=TEXT, fontsize=11, fontweight="bold")
    a1.legend(loc="upper left", bbox_to_anchor=(0, -0.13), ncol=3, frameon=False, fontsize=9, labelcolor=TEXT,
              handletextpad=0.3, columnspacing=1.2)

    # right: human - agent, paired, with 90% CI
    for i, r in enumerate(rows):
        g, ci = r["gap"], r["ci"]
        lo, hi = max(g - ci, -RIGHT_LIM), min(g + ci, RIGHT_LIM)
        a2.plot([lo, hi], [i, i], color=TEXT2, lw=2, solid_capstyle="round", zorder=2)
        if abs(g) <= RIGHT_LIM:
            sig = abs(g) > ci
            a2.scatter([g], [i], s=50, zorder=3, color=TEXT if sig else SURFACE, edgecolor=TEXT, linewidth=1.6)
        else:                                             # off-scale point: arrow at the edge plus its value
            edge = RIGHT_LIM * (1 if g > 0 else -1)
            a2.annotate("", xy=(edge, i), xytext=(edge * 0.78, i),
                        arrowprops=dict(arrowstyle="-|>", color=TEXT, lw=1.6), zorder=3)
            a2.text(edge * 0.74, i + 0.28, f"{g:+.1f} ± {ci:.1f}", color=TEXT, fontsize=8.5,
                    ha="left" if g < 0 else "right", va="bottom")
    a2.set_xlim(-RIGHT_LIM, RIGHT_LIM)
    a2.set_xticks(range(-5, 6), [f"{x:+d}" if x else "0" for x in range(-5, 6)])
    a2.set_xlabel("Human lost − agent lost (points of nominal lost demand)\n← human loses fewer      agent loses fewer →",
                  color=TEXT2)
    a2.set_title("Agent vs human team, paired by seed (90% CI)", loc="left", color=TEXT, fontsize=11,
                 fontweight="bold")
    a2.text(1.0, -0.145, "● filled: difference is significant      ○ hollow: within noise", color=TEXT,
            fontsize=9, ha="right", va="top", transform=a2.transAxes)

    a1.set_yticks(range(n), [r["label"] for r in rows], color=TEXT)
    a1.set_ylim(-0.6, n - 0.4)
    fig.suptitle("Lost demand: how much each approach changes it", x=0.012, ha="left", fontsize=13,
                 fontweight="bold", color=TEXT, y=0.985)
    fig.text(0.012, 0.94, "medium-supplygraph · 10 seeds · scored in the hidden true world · "
             "1 point = 1% of the nominal lost demand (1,467 units)", fontsize=9, color=TEXT2)
    fig.text(0.012, 0.012,
             "Grey rows (class 9): do nothing keeps the old plan and breaks the rule; agent and human team place no orders "
             "until their plan is ready (1 day vs 5 days), so following the rule costs demand.\n"
             "* 0015 was not delivered (the relaxation guard blocked the correct draft); its points show what it "
             "would have done.",
             fontsize=8, color=TEXT2, va="bottom")
    fig.subplots_adjust(left=0.2, right=0.985, top=0.885, bottom=0.2)
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, facecolor=SURFACE)
    print(OUT)


if __name__ == "__main__":
    main()
