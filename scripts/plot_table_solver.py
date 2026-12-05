"""Figures for OPPONENTS.md section 6 (the mirror and the table-solving bot).

Reads saved CSVs only; plays no games. Uses the same style as plot_opponent_results.py.
Writes results/sketch5-mb-expert-iteration/figures/:
  6-searching-opponents   planner win rate vs every opponent on the reserved rosters,
                          reacting opponents (sections 1-3) vs searching ones (section 6)
  7-table-depth           training rosters: each table bot's change vs the mirror, by lookahead
"""

import csv

from plot_opponent_results import GRID, INK, MUTED, RES, SERIES, SURFACE, plt, save

TABLE = RES / "table-solver"
REACT, SEARCH = SERIES[0], SERIES[1]


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def reserved_points():
    """(group, label, win %, low, high, searching?) for every reserved-roster opponent."""
    pts = []
    names = {"bc-native": "BC (own preview)", "random": "BC, random preview",
             "listed": "BC, listed preview"}
    for r in rows(RES / "preview-panel/results.csv"):
        pts.append(("Preview", names[r["arm"]], r["win_pct"], r["low"], r["high"], False))
    ex = {r["opponent"]: r for f in ("reserved-prior-2.csv", "reserved-planner-2.csv")
          for r in rows(RES / "exploiter" / f)}
    for key, label in (("start", "Indep. PPO (start)"), ("exploiter-prior-2", "Exploiter vs prior"),
                       ("exploiter-planner-2", "Exploiter vs full planner")):
        r = ex[key]
        pts.append(("Exploiter (1st try)", label, r["planner_win_pct"], r["low"], r["high"], False))
    for r in rows(RES / "style-bots/reserved-final.csv"):
        label = ("Untrained start" if r["opponent"] == "start"
                 else r["opponent"].split("-")[1].capitalize() + " bot")
        pts.append(("Style bots", label, r["planner_win_pct"], r["low"], r["high"], False))
    names = {"bc": "BC (same games)", "mirror-bc": "Mirror: BC + planner search",
             "table-styles-d3": "Table bot (mixes, 3-turn)"}
    for r in rows(TABLE / "reserved.csv"):
        pts.append(("Searching opponents (section 6)", names[r["opponent"]],
                    r["planner_win_pct"], r["low"], r["high"], r["opponent"] != "bc"))
    return [(g, lab, float(p), float(lo), float(hi), s) for g, lab, p, lo, hi, s in pts]


def searching_opponents():
    pts = reserved_points()
    fig, ax = plt.subplots(figsize=(8, 7.4))
    y, ticks, labels, group = 0, [], [], None
    for g, lab, pct, lo, hi, searching in pts:
        if g != group:
            y += 0.6 if group else 0
            ax.text(51, y, g, color=INK, fontweight="bold", va="center", fontsize=9)
            y += 1
            group = g
        color = SEARCH if searching else REACT
        ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round")
        ax.plot(pct, y, "o", ms=7, color=color, mec=SURFACE, mew=2)
        ax.text(hi + 0.5, y, f"{pct:.1f}%", va="center", color=MUTED, fontsize=8.5)
        ticks.append(y)
        labels.append(lab)
        y += 1
    ax.axvline(50, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.text(50.4, y - 0.35, "50%: even", color=MUTED, fontsize=8.5, va="center")
    ax.set_yticks(ticks, labels)
    ax.set_ylim(y, -0.8)
    ax.set_xlim(46, 101)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Planner win rate on the 16 reserved rosters (95% interval, 2,048 games each)")
    ax.plot([], [], "o-", color=REACT, label="Reacts to the board")
    ax.plot([], [], "o-", color=SEARCH, label="Searches ahead")
    ax.legend(loc="center", bbox_to_anchor=(0.3, 0.8), frameon=False, labelcolor=MUTED,
              fontsize=8.5)
    ax.set_title("The planner wins 80–89% against opponents that react,\n"
                 "but only about 58% against opponents that search")
    save(fig, "6-searching-opponents")


def table_depth():
    data = {r["opponent"]: r for r in rows(TABLE / "train.csv")}
    arms = [("table-bc", "Table bot, BC only", False), ("table-styles", "Table bot, style bots", False),
            ("table-bc-d3", "Table bot, BC only", True),
            ("table-styles-d3", "Table bot, style bots", True)]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for y, (key, label, deep) in enumerate(arms):
        r = data[key]
        c, lo, hi = (float(r[k]) for k in ("change_vs_mirror", "change_low", "change_high"))
        color = SEARCH if deep else REACT
        ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round")
        ax.plot(c, y, "o", ms=7, color=color, mec=SURFACE, mew=2)
        ax.text(hi + 0.3, y, f"{c:+.1f} (planner {float(r['planner_win_pct']):.1f}%)",
                va="center", color=MUTED, fontsize=8.5)
    ax.axvline(0, color=INK, lw=1)
    ax.text(-0.3, -1.0, f"mirror: planner wins {float(data['mirror-bc']['planner_win_pct']):.1f}%",
            color=MUTED, fontsize=8.5, ha="right")
    ax.set_yticks(range(len(arms)), [a[1] for a in arms])
    ax.set_ylim(len(arms) - 0.4, -1.6)
    ax.set_xlim(-9, 21)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Change in planner win rate vs the mirror, points\n"
                  "(training rosters, 512 games each, 95% interval)")
    ax.plot([], [], "o-", color=REACT, label="1-turn lookahead, 4 worlds")
    ax.plot([], [], "o-", color=SEARCH, label="3-turn lookahead, 8 worlds (as deep as the mirror)")
    ax.legend(loc="upper right", frameon=False, labelcolor=MUTED, fontsize=8.5)
    ax.set_title("At the mirror's depth, the table bots are as strong as the mirror")
    for spine in ("left",):
        ax.spines[spine].set_color(GRID)
    save(fig, "7-table-depth")


if __name__ == "__main__":
    searching_opponents()
    table_depth()
