"""Count pro-style habits in saved move logs, split by who won.

Reads the `*.moves.jsonl.gz` files that the scoring scripts now write next to their shards
(see `pokemon_rl.move_log`), and counts per game and per side (planner / opponent):

  protect          Protect-type moves used
  hit_protect      own attacks blocked by the other side's Protect (wasted attacks)
  fake_out         Fake Out used
  redirect         Follow Me / Rage Powder used
  speed_set        Tailwind or Trick Room set
  intimidate       Intimidate activations
  switches         voluntary and forced switches after the leads
  faints           own Pokémon fainted
  first_faint_turn turn of the side's first faint (blank if none)

Writes one row per game per side to --out and prints the mean of each count for planner
wins vs planner losses. Description only: it reads games already played and plays nothing.

  .venv/bin/python scripts/summarize_move_logs.py RUN_DIR [RUN_DIR ...] --out moves.csv
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from pokemon_rl.move_log import events, load

PROTECT = {"Protect", "Detect", "Spiky Shield", "King's Shield", "Baneful Bunker", "Silk Trap"}
COUNTS = ("protect", "hit_protect", "fake_out", "redirect", "speed_set", "intimidate",
          "switches", "faints")  # fmt: skip
OTHER = {"planner": "opponent", "opponent": "planner"}


def game_counts(record):
    out = {s: dict.fromkeys(COUNTS, 0) | {"first_faint_turn": ""} for s in OTHER}
    for e in events(record):
        side, kind, name = e["side"], e["kind"], e["name"]
        if side not in out:
            continue
        c = out[side]
        if kind == "move":
            c["protect"] += name in PROTECT
            c["fake_out"] += name == "Fake Out"
            c["redirect"] += name in ("Follow Me", "Rage Powder")
        elif kind == "activate" and name in PROTECT:
            out[OTHER[side]]["hit_protect"] += 1  # the other side's attack hit this Protect
        elif (kind, name) in (("sidestart", "Tailwind"), ("fieldstart", "Trick Room")):
            c["speed_set"] += 1  # counted when it takes effect, so failed attempts are left out
        elif kind == "ability" and name == "Intimidate":
            c["intimidate"] += 1
        elif kind in ("switch", "drag") and e["turn"] > 0:
            c["switches"] += 1
        elif kind == "faint":
            c["faints"] += 1
            if c["first_faint_turn"] == "":
                c["first_faint_turn"] = e["turn"]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dirs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    files = sorted(p for d in args.dirs for p in d.rglob("*.moves.jsonl.gz"))
    if not files:
        raise SystemExit("no *.moves.jsonl.gz files found")
    rows = []
    for record in load(files):
        result = "win" if int(record["reward"]) > 0 else "loss"
        for side, c in game_counts(record).items():
            rows.append(
                dict(
                    opponent=record.get("opponent", ""),
                    own=record["own"],
                    foe=record["foe"],
                    sim=record["sim"],
                    planner_result=result,
                    turns=record["turns"],
                    side=side,
                    **c,
                )
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    games = len(rows) // 2
    print(f"{games} games from {len(files)} files -> {args.out}")
    groups = defaultdict(list)
    for r in rows:
        groups[(r["side"], r["planner_result"])].append(r)
    print("columns: side counted / planner's result in that game")
    print("mean per game".ljust(20) + "".join(f"{s[:4]}/{w:<6}" for s, w in sorted(groups)))
    for k in COUNTS:
        cells = [sum(r[k] for r in groups[g]) / len(groups[g]) for g in sorted(groups)]
        print(k.ljust(20) + "".join(f"{v:<11.2f}" for v in cells))


if __name__ == "__main__":
    main()
