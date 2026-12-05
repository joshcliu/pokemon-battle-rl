"""Archive the matched full battles and verify how many new decisions each start scheme used."""

import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from mb_midgame_starts import ARMS, BANK_SIZE, BUDGET, OUT, RUN
from mb_policy_iteration_eval import SEEDS, SPEC
from vgc_posttrain import atomic_rows


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def roster_names(key):
    return ", ".join(Path(team).stem for team in SPEC[key])


def main():
    summary = json.loads((OUT / "summary.json").read_text())
    audit = read(OUT / "reset-audit.csv")
    assert len(audit) == len(SEEDS) * BANK_SIZE
    for seed in SEEDS:
        rows = [r for r in audit if int(r["seed"]) == seed]
        assert {int(r["game"]) for r in rows} == set(range(BANK_SIZE))
        assert Counter(int(r["requested"]) for r in rows) == {0: 128, 2: 64, 4: 64}
        assert all(int(r["depth"]) in (0, int(r["requested"])) for r in rows)

    records = [r for f in sorted((RUN / "scores").glob("*.csv")) for r in read(f)]
    games = defaultdict(dict)
    seed_wins = Counter()
    team_wins = Counter()
    team_games = Counter()
    for r in records:
        key = int(r["seed"]), int(r["sim"])
        assert r["arm"] in ARMS and r["arm"] not in games[key]
        assert r["reward"] in ("1", "0", "-1")
        games[key][r["arm"]] = r
        won = r["reward"] == "1"
        seed_wins[key[0], r["arm"]] += won
        team_wins[r["own"], r["arm"]] += won
        team_games[r["own"], r["arm"]] += 1
    assert len(games) == summary["games_per_arm"] == 2048
    flips = Counter()
    for row in games.values():
        x, y = (row[a] for a in ARMS)
        assert all(
            x[k] == y[k] for k in ("own", "foe", "seat", "lineup", "opp_lineup", "direction", "k")
        )
        flips[int(y["reward"] == "1") - int(x["reward"] == "1")] += 1
    for arm in ARMS:
        assert sum(seed_wins[s, arm] for s in SEEDS) == summary[f"{arm}_wins"]
    assert flips[1] - flips[-1] == summary["mixed_wins"] - summary["opening_wins"]
    with gzip.open(OUT / "games.csv.gz", "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(records)

    training = []
    for seed in SEEDS:
        for arm in ARMS:
            last = read(OUT / f"training-{arm}-{seed}.csv")[-1]
            eps = read(OUT / f"episodes-{arm}-{seed}.csv")
            assert len(eps) == int(last["finished"]) and int(last["decisions"]) == BUDGET
            depths = Counter(int(r["depth"]) for r in eps)
            assert set(depths) <= ({0} if arm == "opening" else {0, 2, 4})
            live = sum(int(r["live_decisions"]) for r in eps)
            assert live <= BUDGET
            # The running episode can have one additional forced prefix.
            assert int(last["prefix_steps"]) - sum(k * v for k, v in depths.items()) in (0, 2, 4)
            training.append(
                dict(
                    seed=seed,
                    arm=arm,
                    live_decisions=BUDGET,
                    episodes=len(eps),
                    depth0=depths[0],
                    depth2=depths[2],
                    depth4=depths[4],
                    prefix_steps=int(last["prefix_steps"]),
                    elapsed_seconds=float(last["elapsed_seconds"]),
                )
            )
    atomic_rows(OUT / "training-cost.csv", training)
    per_team = []
    for team in sorted({r["own"] for r in records}):
        n = team_games[team, "opening"]
        assert n == team_games[team, "mixed"]
        per_team.append(
            dict(
                team=team,
                games_per_arm=n,
                opening_wins=team_wins[team, "opening"],
                mixed_wins=team_wins[team, "mixed"],
                change_points=round(
                    100 * (team_wins[team, "mixed"] - team_wins[team, "opening"]) / n, 2
                ),
            )
        )
    atomic_rows(OUT / "per-team.csv", per_team)

    n = summary["games_per_arm"]
    lo, hi = summary["paired_ci95"]
    completed = {a: sum(r["episodes"] for r in training if r["arm"] == a) for a in ARMS}
    prefix = sum(r["prefix_steps"] for r in training if r["arm"] == "mixed")
    mixed = [r for r in training if r["arm"] == "mixed"]
    nonopening = sum(r["depth2"] + r["depth4"] for r in mixed)
    time_by_arm = {
        a: np.median([r["elapsed_seconds"] for r in training if r["arm"] == a]) / 60 for a in ARMS
    }
    lines = [
        "# Does practice from midgame positions improve full battles?",
        "",
        f"Opening-only PPO won **{summary['opening_wins']:,}/{n:,}** ({100 * summary['opening_wins'] / n:.2f}%). "
        f"Mixed-start PPO won **{summary['mixed_wins']:,}/{n:,}** ({100 * summary['mixed_wins'] / n:.2f}%). "
        f"The paired change was **{summary['change_points']:+.2f} percentage points** "
        f"(95% interval {lo:+.2f} to {hi:+.2f}). Both policies played from normal team preview "
        "against released VGC-Bench BC, with their greedy battle actors and native BC lineups on both sides.",
        "",
        "| Training seed | Opening-only wins / 512 | Mixed-start wins / 512 | Difference in points |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for seed, delta in zip(SEEDS, summary["seed_change_points"], strict=True):
        lines.append(
            f"| {seed} | {seed_wins[seed, 'opening']} | {seed_wins[seed, 'mixed']} | {delta:+.2f} |"
        )
    lines += [
        "",
        f"Mixed starts picked up {flips[1]} wins on fixtures the control failed to win and gave up "
        f"{flips[-1]} wins on fixtures the control won. The bootstrap resamples training seeds, the two "
        "team pools and seat-stratified simulator replicates, keeping both roster assignments paired. "
        "[Paired scores](summary.json) · [Every game](games.csv.gz) · [Per-team wins](per-team.csv)",
        "",
        "## What changed in training",
        "",
        "Both arms started from Carol Li’s matched round-2 checkpoint, used terminal win/draw/loss rewards "
        "and received 16,384 new PPO decisions per seed. The mixed arm requested 50% openings, 25% starts "
        "after two learner decisions, and 25% after four. A game that had already ended at the requested "
        "depth reverted to its opening. Each archived prefix was replayed against the original frozen BC "
        "opponent. The handoff check compared the observation and legal mask with the original trajectory.",
        "",
        f"Across the four seeds the control finished {completed['opening']:,} practice games and the "
        f"mixed arm finished {completed['mixed']:,}. Of the mixed arm’s finished games, {nonopening:,} "
        f"started after a prefix. Reconstructing those starts and any final unfinished episode consumed "
        f"{prefix:,} extra simulator decision requests across the four runs. Median elapsed learner time "
        f"was {time_by_arm['opening']:.1f} minutes for the control and {time_by_arm['mixed']:.1f} for mixed "
        "starts on shared Sketch5 hardware. [Training counts and timings](training-cost.csv) · "
        "[Archive handoff audit](reset-audit.csv)",
        "",
        "## Exact team matrix",
        "",
        "Training used each seed’s 256 recorded fixtures across the 28- and 20-team pools. For evaluation, "
        "each team in development A faced each team in development B, in both roster assignments. Every "
        "seed and directed pairing had eight simulator replicates with alternating seats. The 12 teams "
        "were held out of this PPO training and had been used in earlier development studies.",
        "",
        "| Pool | Teams |",
        "| --- | --- |",
    ]
    for label, key in (
        ("Training A", "own_train"),
        ("Training B", "foe_train"),
        ("Development A", "validation_a"),
        ("Development B", "validation_b"),
    ):
        lines.append(f"| {label} | {roster_names(key)} |")
    lines += [
        "",
        "[Prespecified pilot](../../docs/midgame-starts.md) · "
        "[Trainer and evaluation](../../scripts/mb_midgame_starts.py) · [Run hashes](protocol.sha256)",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
