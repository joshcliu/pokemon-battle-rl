"""Train BC-initialized PPO with win-chance potential shaping, matched to the reward factorial.

The potential is 2 * P(win) - 1 from the planner's 23-feature logistic midgame value.
The long comparison also trains unshaped PPO ("none") and opposing-KO shaping ("alive") with
the same code, saving checkpoints along the way.
Everything else (rosters, seeds, battle schedule, PPO settings) copies the PPO arms of
scripts/mb_reward_factorial.py, so the new arm pairs game-for-game with its unshaped PPO arm.
"""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from mb_midgame_plan import features, projection, valid
from mb_policy import FineTune, update_ppo
from mb_reward_factorial import SPEC as BASE
from mb_reward_factorial import verify_assets
from vgc_posttrain import ROOT, Match, atomic_rows, batch_obs

from pokemon_rl.rewards import public_board, shaped_outcome, win_chance_potential

OUT = ROOT / "results/sketch5-mb-winprob-shaping"
RUN = ROOT / "runs/sketch5-mb-winprob-shaping"
SPEC = json.loads((OUT / "protocol.json").read_text())


def value_weights(seed):
    path = next(p for p in SPEC["value_weights"] if p.endswith(f"seed-{seed}.npy"))
    if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != SPEC["value_weights"][path]:
        raise ValueError(f"Unexpected win-chance weights in {path}")
    return np.load(ROOT / path)


class WinChance:
    """Win-chance potential of the learner's public view, reusing the last valid value."""

    def __init__(self, beta):
        self.beta = beta
        self.calls = self.fallbacks = 0
        self.last = 0.0

    def start(self, view):
        self.last = 0.0
        return self(view)

    def __call__(self, view):
        self.calls += 1
        pos = projection(view)
        if valid(pos):
            self.last = win_chance_potential(features(pos), self.beta)
        else:
            self.fallbacks += 1
        return self.last


class Constant:
    calls = fallbacks = 0

    def start(self, view):
        return 0.0

    def __call__(self, view):
        return 0.0


class KnockedOut(Constant):
    """Fraction of the opponent's four Pokemon that have fainted (the factorial's KO potential)."""

    def __call__(self, view):
        self.calls += 1
        return public_board(view)[1]

    start = __call__


def shaping(reward, seed):
    """Potential and coefficient for one reward arm."""
    if reward == "none":
        return Constant(), 0.0
    if reward == "alive":
        return KnockedOut(), SPEC["long"]["alive_coefficient"]
    return WinChance(value_weights(seed)), SPEC["winprob_coefficient"]


def save(model, dest, name, *, reward, seed, steps, first_rollout):
    tmp = dest / f"{name}.tmp"
    torch.save(
        dict(
            arm="native",
            algorithm="ppo",
            reward=reward,
            seed=seed,
            steps=steps,
            first_rollout=first_rollout,
            state=model.state_dict(),
        ),
        tmp,
    )
    tmp.replace(dest / f"{name}.pt")


def factorial_first_rollout(seed):
    with (ROOT / "results/sketch5-mb-reward-factorial/checkpoints.csv").open() as handle:
        for row in csv.DictReader(handle):
            if (row["algorithm"], row["mode"], row["training_seed"]) == ("ppo", "none", str(seed)):
                return row["first_256_actions_outcomes_sha256"]
    raise KeyError(seed)


def train(seed, steps, dest, *, reward="winprob", checkpoints=()):
    """Train one arm. A rerun after preemption restarts from scratch; training is deterministic."""
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "policy.pt").is_file():
        return torch.load(dest / "policy.pt")["first_rollout"]
    # Same seeding order as the PPO arms of mb_reward_factorial.train.
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    match = Match()
    model = FineTune("native")
    rng = np.random.default_rng(390_000 + seed)
    sampling = torch.Generator().manual_seed(seed + 400)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-5, eps=1e-5)
    torch.manual_seed(seed + 900)
    gamma = SPEC["gamma"]
    potential, weight = shaping(reward, seed)
    episodes, logs = [], []

    def reset():
        own = str(rng.choice(BASE["own_train"]))
        foe = str(rng.choice(BASE["foe_train"]))
        battle_seed = 100_000_000 + seed * 1_000_000 + len(episodes)
        side = ("p1", "p2")[len(episodes) % 2]
        match.reset(own, foe, battle_seed, side)
        return dict(seed=battle_seed, own=Path(own).stem, foe=Path(foe).stem, side=side)

    episode = reset()
    current = initial = potential.start(match.view)
    episode_discount, discounted_shape = 1.0, 0.0
    first_rollout = hashlib.sha256()
    started = time.time()
    for end in range(256, steps + 1, 256):
        data, actions, logp, values, rewards, dones = [], [], [], [], [], []
        shape_abs = 0.0
        with torch.no_grad():
            for _ in range(256):
                ob = match.obs()
                a, v, lp = model(batch_obs(ob))
                done, outcome = match.step(a[0].tolist())
                after = 0.0 if done else potential(match.view)
                reward, shape, _ = shaped_outcome(
                    outcome,
                    (current, 0.0),
                    (after, 0.0),
                    terminal=done,
                    gamma=gamma,
                    hp_weight=weight,
                    ko_weight=0.0,
                )
                if end == 256:
                    first_rollout.update(a.numpy().tobytes())
                    first_rollout.update(bytes([outcome + 1, done]))
                shape_abs += abs(shape)
                discounted_shape += episode_discount * shape
                episode_discount *= gamma
                data.append(ob)
                actions.append(a[0])
                logp.append(lp.item())
                values.append(v.item())
                rewards.append(reward)
                dones.append(done)
                if done:
                    assert abs(discounted_shape + weight * initial) < 1e-6
                    episodes.append(
                        {
                            **episode,
                            "reward": outcome,
                            "turns": match.battle.turn,
                            "start_potential": initial,
                        }
                    )
                    episode = reset()
                    current = initial = potential.start(match.view)
                    episode_discount, discounted_shape = 1.0, 0.0
                else:
                    current = after
            bootstrap = model.base.predict_values(batch_obs(match.obs())).item()
        loss = update_ppo(
            model, optimizer, sampling, data, actions, logp, values, rewards, dones, bootstrap
        )
        logs.append(
            dict(
                steps=end,
                games=len(episodes),
                wins=sum(e["reward"] == 1 for e in episodes),
                shape_abs=shape_abs,
                potential_calls=potential.calls,
                potential_fallbacks=potential.fallbacks,
                seconds=round(time.time() - started, 1),
                loss=loss,
            )
        )
        atomic_rows(dest / "training.csv", logs)
        if end % 4096 == 0 or end == steps:
            print(reward, seed, logs[-1], flush=True)
        meta = dict(reward=reward, seed=seed, steps=end, first_rollout=first_rollout.hexdigest())
        if end in checkpoints:
            save(model, dest, f"policy-{end}", **meta)
    atomic_rows(dest / "episodes.csv", episodes)
    save(model, dest, "policy", **meta)
    return first_rollout.hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("seed", type=int, choices=SPEC["training_seeds"])
    ap.add_argument("--reward", choices=["none", "winprob", "alive"], default="winprob")
    ap.add_argument(
        "--long",
        action="store_true",
        help="Train the long-budget arm with checkpoints (protocol section 'long')",
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="Train the 4,096-decision arm that must reproduce the factorial's unshaped PPO",
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="Train one 256-decision block into a scratch folder, time it and check the schedule",
    )
    args = ap.parse_args()
    verify_assets()
    if args.smoke:
        digest = train(args.seed, 256, RUN / "smoke" / f"seed-{args.seed}")
        expected = factorial_first_rollout(args.seed)
        print("first 256 actions match factorial:", digest == expected, digest, expected)
    elif args.long:
        long = SPEC["long"]
        train(
            args.seed,
            long["steps"],
            RUN / "long" / f"{args.reward}-{args.seed}",
            reward=args.reward,
            checkpoints=long["checkpoints"],
        )
    elif args.check:
        digest = train(args.seed, SPEC["steps"], RUN / "check" / f"none-{args.seed}", reward="none")
        assert digest == factorial_first_rollout(args.seed), "Schedule differs from the factorial"
    else:
        train(args.seed, SPEC["steps"], RUN / f"ppo-{args.reward}-{args.seed}", reward=args.reward)
