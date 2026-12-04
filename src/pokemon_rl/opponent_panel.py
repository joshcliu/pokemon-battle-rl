"""Pure helpers for the opponent-diversity tests: preview variants (#3) and the planner exploiter (#5).

Nothing here touches the simulator, so the unit tests can run anywhere.
"""

import numpy as np

# Simulator seed bases. Earlier work uses up to 993M (confirmation 990M-992M, heuristic bots 993M).
PREVIEW_BASE = 994_000_000  # BC battle pilot with other team previews, reserved rosters
EXPLOIT_EVAL_BASE = 995_000_000  # exploiter vs frozen planner, reserved rosters
EXPLOIT_TRAIN_BASE = 996_000_000  # exploiter training games, training rosters only
TRAIN_SLOT = 100_000  # games per (target, exploiter seed) training slot

PREVIEWS = ("bc-native", "random", "listed")
TARGETS = ("prior", "planner")


def random_lineup(sim: int) -> str:
    """Four distinct slots out of six, first two lead; fixed by the simulator seed."""
    rng = np.random.default_rng([994, sim])
    return "".join(str(int(x) + 1) for x in rng.permutation(6)[:4])


def preview_lineup(kind: str, sim: int) -> str:
    if kind == "random":
        return random_lineup(sim)
    if kind == "listed":
        return "1234"  # the published team order: first two lead, next two in back
    raise ValueError(f"no fixed lineup for preview {kind!r}")


def train_sim(target: str, seed: int, game: int) -> int:
    if target not in TARGETS:
        raise ValueError(f"unknown target {target!r}")
    if not 2 <= seed <= 5:
        raise ValueError(f"exploiter seed {seed} outside 2-5")
    if not 0 <= game < TRAIN_SLOT:
        raise ValueError(f"game {game} outside 0-{TRAIN_SLOT - 1}")
    slot = 4 * TARGETS.index(target) + seed - 2
    return EXPLOIT_TRAIN_BASE + TRAIN_SLOT * slot + game


def train_game(target, seed, game, rosters, pilot_seeds):
    """Which planner pilot, rosters and seat a training game uses. Deterministic per game."""
    rng = np.random.default_rng([996, TARGETS.index(target), seed, game])
    mine, theirs = rng.choice(len(rosters), size=2, replace=False)
    return dict(
        pilot=pilot_seeds[game % len(pilot_seeds)],
        exploiter_team=rosters[int(mine)],
        planner_team=rosters[int(theirs)],
        side=("p1", "p2")[(game // len(pilot_seeds)) % 2],
        sim=train_sim(target, seed, game),
    )


def episode_advantages(rewards, values, gamma=0.99, lam=0.95):
    """GAE for one complete episode (terminal after the last decision). Returns (adv, returns)."""
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if rewards.shape != values.shape or rewards.ndim != 1 or not len(rewards):
        raise ValueError("need matching, non-empty 1-D rewards and values")
    adv = np.zeros_like(values)
    running = 0.0
    for t in range(len(values) - 1, -1, -1):
        following = values[t + 1] if t + 1 < len(values) else 0.0
        delta = rewards[t] + gamma * following - values[t]
        running = delta + gamma * lam * running
        adv[t] = running
    return adv, adv + values


def checkpoints_crossed(before: int, after: int, marks) -> list[int]:
    """Checkpoint marks (in decisions) reached by moving from `before` to `after`."""
    return [m for m in marks if before < m <= after]


# ---------------------------------------------------------------- style bots (reward-shaped opponents)

STYLE_TRAIN_BASE = 997_000_000  # style-bot training games vs BC, training rosters only
# Training uses 997.0M-998.6M (16 slots of 100k), so the reserved measurement starts at 999M.
STYLE_EVAL_BASE = 999_000_000  # frozen planner vs each style bot, reserved rosters
STYLES = ("offense", "preserve", "guard", "tempo")
SPEED_MOVES = ("Tailwind", "Trick Room", "Icy Wind", "Electroweb")


def style_sim(style: str, seed: int, game: int) -> int:
    if style not in STYLES:
        raise ValueError(f"unknown style {style!r}")
    if not 2 <= seed <= 5:
        raise ValueError(f"style seed {seed} outside 2-5")
    if not 0 <= game < TRAIN_SLOT:
        raise ValueError(f"game {game} outside 0-{TRAIN_SLOT - 1}")
    return STYLE_TRAIN_BASE + TRAIN_SLOT * (4 * STYLES.index(style) + seed - 2) + game


def style_game(style, seed, game, learner_rosters, rosters):
    """Rosters and seat for one style-bot training game against BC. Deterministic per game."""
    rng = np.random.default_rng([997, STYLES.index(style), seed, game])
    mine = learner_rosters[int(rng.integers(len(learner_rosters)))]
    others = [r for r in rosters if r != mine]
    return dict(
        learner_team=mine,
        bc_team=others[int(rng.integers(len(others)))],
        side=("p1", "p2")[game % 2],
        sim=style_sim(style, seed, game),
    )


def style_bonus(style: str, before: dict, after: dict, slots) -> float:
    """Per-decision reward added to the +1/-1 outcome for one style.

    `before`/`after` are boards (own_deficit, foe_deficit, own_fainted, foe_fainted; deficits
    are summed missing-HP fractions over the team, 0-4). `slots` are the two chosen orders'
    categories: pass, switch, protect, speed-set, speed-hit, fakeout, attack, setup, status.
    """
    if style == "offense":  # chip and KO the opponent, ignore own losses
        return (after["foe_deficit"] - before["foe_deficit"]) / 4 + 0.25 * (
            after["foe_fainted"] - before["foe_fainted"]
        )
    if style == "preserve":  # keep every own Pokemon healthy and alive
        return -(after["own_deficit"] - before["own_deficit"]) / 4 - 0.25 * (
            after["own_fainted"] - before["own_fainted"]
        )
    a, b = slots
    if style == "guard":  # one Pokemon protects while its partner attacks
        if {a, b} == {"protect", "attack"}:
            return 0.1
        return -0.1 if a == b == "protect" else 0.0
    if style == "tempo":  # set speed control early, ideally behind Fake Out
        bonus = 0.3 * [a, b].count("speed-set") + 0.1 * [a, b].count("speed-hit")
        if {a, b} == {"fakeout", "speed-set"}:
            bonus += 0.15
        return bonus
    raise ValueError(f"unknown style {style!r}")
