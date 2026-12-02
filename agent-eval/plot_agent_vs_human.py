"""Agent (plan from day 1) vs human team (same plan from day 5): paired per-seed differences with 95% CIs.
Two figures: class 9 rules in agent_vs_human_95ci_rules.png, every other entry in agent_vs_human_95ci.png.

  left   lost units avoided by the agent (human lost - agent lost), thousands of units
  right  cost saved by the agent (human cost - agent cost), thousands

  .venv/bin/python agent-eval/plot_agent_vs_human.py   (from digital_twin/) -> agent-eval/figures/agent_vs_human_95ci.png
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402

from plot_lost_demand import NAMES                    # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures" / "agent_vs_human_95ci.png"
SURFACE, TEXT, TEXT2, GRID, BAND = "#ffffff", "#191919", "#666666", "#e6e6e6", "#f5f5f5"
WIN = "#f47230"                                       # agent's colour in the other figures
T95 = 2.262                                           # t quantile, 9 degrees of freedom, two-sided 95%


def load() -> list[dict]:
    rows = []
    for f in sorted(HERE.glob("medium-supplygraph/*/evaluation.json")):
        r = json.loads(f.read_text())
        num = r["entry"].split("-")[2].split("_")[0]
        p = r["per_seed"]
        row = {"label": NAMES[num] + ("  *" if not r["delivered_by_system"] else ""),
               "rule": r["classes"][0].startswith("9.")}
        for field in ("lost_units", "cost"):
            d = [(h[field] - a[field]) / 1000 for a, h in zip(p["agent"], p["human"])]
            m, ci = st.mean(d), T95 * st.stdev(d) / len(d) ** 0.5
            row[field] = (m, ci, (m - ci > 0) - (m + ci < 0))   # +1 agent wins, -1 human wins, 0 within noise
        rows.append(row)
    rows.sort(key=lambda r: r["lost_units"][0])           # largest gain at the top
    return rows


def panel(ax, rows, field, xlabel, title):
    mixed = len({r["rule"] for r in rows}) > 1
    for i, r in enumerate(rows):
        if r["rule"] and mixed:
            ax.axhspan(i - 0.5, i + 0.5, color=BAND, zorder=0, lw=0)
        m, ci, sig = r[field]
        ax.plot([m - ci, m + ci], [i, i], color=WIN if sig > 0 else TEXT2, lw=2.2, solid_capstyle="round", zorder=2)
        ax.scatter([m], [i], s=52, zorder=3, color=WIN if sig > 0 else SURFACE,
                   edgecolor=WIN if sig > 0 else TEXT2, linewidth=1.6)
        txt = f"{m:+,.1f} ± {ci:,.1f}" if abs(m) >= 1 or ci >= 1 else f"{m:+,.2f} ± {ci:,.2f}"
        ax.text(m + ci, i, "  " + txt, va="center", ha="left", fontsize=8, color=TEXT if sig else TEXT2)
    ax.axvline(0, color=TEXT2, lw=1, zorder=1)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, colors=TEXT2)
    ax.set_xlabel(xlabel, color=TEXT2)
    ax.set_title(title, loc="left", color=TEXT, fontsize=11, fontweight="bold")


def xlim(rows, field):
    lo = min(0.0, min(r[field][0] - r[field][1] for r in rows))
    hi = max(r[field][0] + r[field][1] for r in rows)
    span = hi - lo
    return lo - 0.06 * span, hi + 0.32 * span        # room on the right for the value labels


FIGURES = [
    {"out": "agent_vs_human_95ci.png", "rules": False, "height": 6.6,
     "title": "Agent (plan from day 1) vs human team (same plan from day 5)",
     "note": "Class 9 rules are in a separate figure (agent_vs_human_95ci_rules.png).\n"
             "* Not delivered by the system (the relaxation guard blocked the correct draft); its points show what it "
             "would have done."},
    {"out": "agent_vs_human_95ci_rules.png", "rules": True, "height": 3.6,
     "title": "Management rules (class 9): agent (plan from day 1) vs human team (same plan from day 5)",
     "note": "Before its plan is ready, a team places no orders (1 day for the agent, 5 for the human team), "
             "so the rule is never broken."},
]


def draw(rows, spec) -> Path:
    n = len(rows)
    h = spec["height"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, h), dpi=200, sharey=True, gridspec_kw={"wspace": 0.12})
    fig.patch.set_facecolor(SURFACE)
    for ax in (a1, a2):
        ax.set_facecolor(SURFACE)
    panel(a1, rows, "lost_units", "Lost units avoided by the agent (thousands)\n← human loses fewer      agent loses fewer →",
          "Lost demand")
    panel(a2, rows, "cost", "Cost saved by the agent (thousands)\n← human cheaper      agent cheaper →", "Total cost")
    a1.set_xlim(*xlim(rows, "lost_units"))
    a2.set_xlim(*xlim(rows, "cost"))
    a1.set_yticks(range(n), [r["label"] for r in rows], color=TEXT)
    a1.set_ylim(-0.6, n - 0.4)

    inch = 1 / h                                      # header and footer in inches, so both heights look alike
    fig.suptitle(spec["title"], x=0.012, ha="left", fontsize=13, fontweight="bold", color=TEXT, y=1 - 0.12 * inch)
    fig.text(0.012, 1 - 0.47 * inch, "medium-supplygraph · human − agent, paired by seed over 10 seeds · mean ± 95% CI · "
             "scored in the hidden true world · sorted by lost units avoided", fontsize=9, color=TEXT2)
    y = 1 - 0.72 * inch
    fig.text(0.012, y, "●", fontsize=11, color=WIN, va="center")
    fig.text(0.026, y, "agent significantly better (95% CI above 0)", fontsize=9, color=TEXT, va="center")
    fig.text(0.255, y, "○", fontsize=11, color=TEXT2, va="center")
    fig.text(0.269, y, "within noise", fontsize=9, color=TEXT, va="center")
    fig.text(0.012, 0.1 * inch, spec["note"], fontsize=8, color=TEXT2, va="bottom")
    fig.subplots_adjust(left=0.17, right=0.975, top=1 - 1.25 * inch, bottom=1.2 * inch)
    out = OUT.parent / spec["out"]
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return out


def main() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    rows = load()
    for spec in FIGURES:
        print(draw([r for r in rows if r["rule"] == spec["rules"]], spec))


if __name__ == "__main__":
    main()
