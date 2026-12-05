"""Loss rate of the frozen planner by held item brought, on games it already played.

Description only: reads the same 38,912 learned-opponent games as
`analyze_mb_planner_losses.py` (reserved rosters), plays nothing, trains nothing.
For each item it reports how many of the 16 reserved rosters carry it, and the
within-matchup difference in the planner's loss rate when the opponent (or the planner)
brought a Pokémon holding that item, using the same cell-stratified comparison and
bootstrap as the loss analysis. Treat results as hypotheses for training rosters.

  .venv/bin/python scripts/analyze_mb_item_exposure.py
"""

import csv
from collections import Counter

from analyze_mb_planner_losses import (
    NOT_MEGA,
    RES,
    load_games,
    load_teams,
    picks,
    stratified_rd,
)

OUT = RES / "loss-analysis" / "loss_by_item.csv"
WEATHER_ROCKS = {"Damp Rock", "Heat Rock", "Smooth Rock", "Icy Rock"}
CHOICE = {"Choice Scarf", "Choice Specs", "Choice Band"}


def group(item):
    if item.endswith("ite") and item not in NOT_MEGA:
        return "Mega Stone"
    if item in WEATHER_ROCKS:
        return "Weather rock"
    return item


def main():
    teams, _, order = load_teams()
    games = [g for g in load_games() if g["family"] == "learned"]
    carriers = Counter(group(m["item"]) for t in order for m in teams[t])
    rosters = Counter(g for t in order for g in {group(m["item"]) for m in teams[t]})
    names = sorted(rosters, key=lambda k: (-rosters[k], k))
    names += ["Any Choice item"]
    rows = []
    for name in names:
        has = (lambda m: group(m["item"]) in CHOICE) if name == "Any Choice item" else None
        if has is None:
            has = lambda m, name=name: group(m["item"]) == name  # noqa: E731
        row = {
            "item": name,
            "rosters_with_it": sum(any(has(m) for m in teams[t]) for t in order),
            "holders": sum(has(m) for t in order for m in teams[t]),
        }
        for role, col, tk in (("opponent", "opp_lineup", "foe"), ("planner", "lineup", "own")):
            gs = [g for g in games if any(has(m) for m in teams[g[tk]])]
            rd = stratified_rd(
                gs,
                lambda g, col=col, tk=tk: any(has(m) for m in picks(g[col], teams[g[tk]])),
                lambda g: (g["own"], g["foe"], g["opponent"]),
            )
            if rd:
                row |= {
                    f"{role}_strata": rd["strata"],
                    f"{role}_brought_loss_rate": rd["exposed_loss_rate"],
                    f"{role}_not_brought_loss_rate": rd["other_loss_rate"],
                    f"{role}_within_cell_diff": rd["within_cell_diff"],
                    f"{role}_boot_lo": rd["boot_lo"],
                    f"{role}_boot_hi": rd["boot_hi"],
                }
        rows.append(row)
    fields = sorted(
        {k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99
    )
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(games)} games; {sum(carriers.values())} Pokémon on 16 rosters -> {OUT}")
    print(
        f"{'item':<18}{'rosters':>8}  opponent brought: diff [95%]        planner brought: diff [95%]"
    )
    for r in rows:

        def cell(role):
            if f"{role}_within_cell_diff" not in r:
                return "—".ljust(28)
            return (f"{100 * r[f'{role}_within_cell_diff']:+5.1f} "
                    f"[{100 * r[f'{role}_boot_lo']:+5.1f},{100 * r[f'{role}_boot_hi']:+5.1f}]"
                    f" n={r[f'{role}_strata']}").ljust(28)  # fmt: skip

        print(f"{r['item']:<18}{r['rosters_with_it']:>8}  {cell('opponent')}  {cell('planner')}")


if __name__ == "__main__":
    main()
