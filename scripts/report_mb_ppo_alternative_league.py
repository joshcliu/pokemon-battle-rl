"""Match every promoted challenger to the actual six-order incumbent, game for game."""
from math import isclose
from math import ceil

import eval_mb_joint_iql as league_eval
import eval_mb_ppo_alternative_moves as proposals
import eval_mb_terminal_leaf_values as leaf
import eval_mb_world_risk_ppo as risk


def interval(values):
    low, high = values
    return f"[{100 * low:+.2f}, {100 * high:+.2f}]"


def main():
    data, league = proposals.data, proposals.league
    seeds = list(data.SEEDS)
    parent = proposals.study.PARENT
    baseline = league_eval.score(league_eval.label(parent), "screen", seeds)
    lines = [
        "# Joint PPO proposals in full games", "",
        "Each side brings its native behavior-cloned four from team preview. The primary and leaf comparisons share fixtures. The world-weight comparison used a separate set of 64 reciprocal pairings. Each selection score below uses 128 complete games per policy.", "",
        "| Study | Player | Selection score | Frozen league score [95%] | Difference from six-order incumbent, points [paired 95%] |",
        "|---|---|---:|---:|---:|",
    ]
    audit = {}
    for module, study_name, labels in (
        (proposals, "Joint proposals", dict(zip(proposals.ARMS, proposals.TITLES, strict=True))),
        (leaf, "Search leaf", dict(zip(leaf.ARMS, ("Incumbent", "Refitted 23 features", "Added reserve matchups"), strict=True))),
        (risk, "World weighting", dict(zip(risk.ARMS, ("Incumbent", "Mean value", "Learned tail weights"), strict=True))),
    ):
        assert int((module.RUN / "evaluation.status").read_text()) == 0
        selection = data.read(module.OUT / "selection.json")
        verified = data.read(module.OUT / "verified.json")
        if selection.get("played") is False:
            assert not selection["selected"] and not verified["screen"]
            continue
        assert len(selection["fixtures"]) == 128
        selected = selection["selected"]
        assert bool(selected) == bool(verified["screen"])
        for arm, name in labels.items():
            frozen, delta = "—", "—"
            if arm == parent or arm == selected:
                score = baseline if arm == parent else verified["screen"]
                assert score["games"] == 640 and score["seeds"] == seeds
                lo, hi = score["interval"]
                frozen = f"{score['weighted_score']:.2%} [{lo:.2%}, {hi:.2%}]"
                if arm == parent:
                    delta = "Reference"
                else:
                    paired = league_eval.compare(league_eval.label(parent), league_eval.label(arm), "screen", seeds)
                    assert isclose(paired["weighted_delta"], score["weighted_score"] - baseline["weighted_score"], abs_tol=1e-10)
                    league.write_locked(module.OUT / "against-six-order.json", paired)
                    delta = f"{100 * paired['weighted_delta']:+.2f} {interval(paired['paired_95_ci'])}"
                    confirmation = verified["confirmation"]
                    assert (score["weighted_score"] >= .70) == bool(confirmation)
                    if confirmation:
                        assert confirmation["games"] == 1280 and confirmation["seeds"] == seeds
                    audit[arm] = dict(wins=score["wins"], draws=score["draws"], score=score["weighted_score"],
                                      change=paired, confirmation=confirmation)
            lines.append(f"| {study_name} | {name} | {selection['scores'][arm]:.2%} | {frozen} | {delta} |")
    if audit:
        lines.extend(["", "## Frozen league breakdown", "",
            "The 640 fixtures give each opponent 128 games. Each search champion contributes 32.5% of the benchmark. Each of the three other opponents contributes 11⅔%. The confidence intervals resample whole roster pairings, conditional on the four checkpoint seeds.", "",
            "| Selected player | Opponent | Wins – draws – losses | Score | Changed wins / changed losses vs incumbent |",
            "|---|---|---|---:|---|"])
    for arm, result in audit.items():
        score = league_eval.score(league_eval.label(arm), "screen", seeds)
        for opponent, row in score["per_opponent"].items():
            changes = result["change"]["per_opponent"][opponent]
            losses = row["games"] - row["wins"] - row["draws"]
            lines.append(f"| {arm} | {opponent} | {row['wins']} – {row['draws']} – {losses} | {row['score']:.2%} | {changes['improved']} / {changes['regressed']} |")
        confirmed = result["confirmation"]
        if confirmed:
            lines.extend(["", f"On 1,280 fresh confirmation games, {arm} scored {confirmed['weighted_score']:.2%}."])
        if arm == proposals.study.FREE:
            champions = ("champion-heuristic", "champion-bc-reply")
            weights = data.read(league.OUT / "weights.json")["weights"]
            champion_games = [score["per_opponent"][op]["games"] for op in champions]
            assert champion_games == [128, 128]
            per_extra_win = sum(weights[op] for op in champions) / 128
            wins_needed = max(0, ceil((.70-score["weighted_score"])/per_extra_win-1e-10))
            lines.extend(["", f"With the three other opponent results fixed, {wins_needed} additional wins against each champion on these 128-game rows would bring the weighted screen score to at least 70%. The separate 1,280-game confirmation would still be required."])
    lines.extend(["", "## What the PPO update contributed", ""])
    selection = data.read(proposals.OUT / "selection.json")
    for i, j, label in ((4, 2, "With the usual policy prior"), (5, 3, "With simulated value alone")):
        change = selection["paired"][proposals.ARMS[i] + "/" + proposals.ARMS[j]]
        lines.append(f"- {label}, updating the PPO transformer changed the 128-game score by {100 * change['delta']:+.2f} points {interval(change['interval'])}. {change['improved']} results improved and {change['worsened']} worsened.")
    lines.extend(["", "The branch diagnostic chooses a move on three matched draws and checks it on the other three. That measures whether the candidates contain a useful alternative. To turn that opportunity into wins, the deployed policy has to recognize the alternative from its legal observations and play the rest of the battle.", "",
        "[Matched branch results](two-slot-coverage.md) · [Exact training boards and teams](boards.json) · [Proposal and leaf selection fixtures](team-matrix.md) · [World-weight selection fixtures](../sketch5-mb-world-risk-ppo/team-matrix.md) · [Frozen league teams, fours and schedules](../sketch5-mb-contextual-reply-learning/team-matrices.json)"])
    (proposals.OUT / "league-comparison.md").write_text("\n".join(lines) + "\n")
    league.write_locked(proposals.OUT / "league-comparison.json", dict(baseline=baseline, promoted=audit))
    print("\n".join(lines[:18]), flush=True)


if __name__ == "__main__":
    main()

