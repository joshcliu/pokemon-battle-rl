"""Test whether alternative commands chosen in simulated matchups transfer to natural replies."""
import hashlib
import json
from pathlib import Path

import numpy as np

import train_mb_joint_payoff as payoff
import mb_natural_payoffs as natural

NAMES = ("forced_to_natural", "natural_to_natural", "forced_minus_natural",
         "planner_to_natural", "forced_change", "natural_change")


def first_best(values):
    return int(np.flatnonzero(values >= values.max() - 1e-10)[0])


def measure(row, draws):
    board = row["board"]
    forced = payoff.normalized(board) @ row["y"].mean(axis=0)
    forced_move = first_best(forced)
    planner_move = first_best(np.asarray(board["scores"]))
    folds = []
    for fit, test in ((draws[:4], draws[4:]), (draws[4:], draws[:4])):
        choice = first_best(fit.mean(axis=0))
        score = test.mean(axis=0)
        folds.append([score[forced_move] - score[0], score[choice] - score[0],
                      score[forced_move] - score[choice], score[planner_move] - score[0],
                      float(forced_move != 0), float(choice != 0)])
    root = payoff.study.root(row["index"])
    return dict(index=row["index"], key=row["key"], op=row["op"],
                own=root["own"], foe=root["foe"], lineup=root["lineup"],
                opp_lineup=root["opp_lineup"], sim=root["sim"], seed=row["seed"],
                turn=board["turn"], orders=board["orders"], replies=board["replies"],
                forecast_mass=board["mass"], forced_pick=forced_move, planner_pick=planner_move,
                natural_picks=[first_best(x.mean(0)) for x in (draws[:4], draws[4:])],
                v=np.mean(folds, axis=0).tolist())


def main():
    payoff.data.init()
    bank = payoff.data.read(natural.OUT / "natural.json")["outcomes"]
    rows = [measure(r, np.asarray(bank[f"{r['index']}-{r['key']}"]))
            for r in payoff.records() if r["held"]]
    assert len(set((r["index"], r["key"]) for r in rows)) == len(rows)
    metrics = dict(zip(NAMES, payoff.paired(rows), strict=True))
    refs = [Path(__file__), natural.OUT / "natural.json", payoff.study.OUT / "branches.json",
            payoff.study.OUT / "matrix.json"]
    hashes = {str(p.relative_to(payoff.data.ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in refs}
    payoff.league.write_locked(natural.OUT / "transfer.json", dict(positions=rows, metrics=metrics, inputs=hashes))
    titles = {"forced_to_natural":"Choose against the top two forecast replies",
              "natural_to_natural":"Choose against four natural champion replies",
              "forced_minus_natural":"Forced selection minus natural selection",
              "planner_to_natural":"Choose by the original planner score"}
    lines = ["# Which training outcomes identify a stronger move?", "",
             f"All {len(rows)} positions came from held-out training-validation rosters against the two archived champions. At each position, the baseline was the incumbent’s allied command and all four commands were legal. Equal weight goes to each champion, then to each matchup. Paired 95% intervals resample matchups within champion.", "",
             "| Method of choosing one allied command | Gain on fresh natural terminal returns, percentage points [95%] |",
             "|---|---:|"]
    for k, title in titles.items():
        z = metrics[k]
        lo, hi = z["interval"]
        lines.append(f"| {title} | {100*z['mean']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] |")
    lines.extend(["", "For forced selection we used all four terminal draws for each of two individually imposed replies, then weighted the replies by their public forecast probabilities. For natural selection we chose on four draws and tested on the other four, rotating the halves. Both methods were evaluated on the same natural draws. Ties favor the incumbent when it is among the maxima. The two methods have different simulation budgets.", "",
                  "The outcomes describe one intervention on a visited board followed by incumbent play. Full-game evaluation measures what happens when the challenger keeps making its own decisions.",
                  "", "[Moves, teams, lineups and estimates](transfer.json) · [Full-game comparison](README.md)"])
    (natural.OUT / "transfer.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()

