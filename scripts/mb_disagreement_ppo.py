"""Collect planner disagreements, train matched PPO controls, and score frozen fresh teams."""

import argparse
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import torch
from mb_expert_feedback_ppo import actor, evaluate, fit, setup
from mb_expert_iteration import (
    GAMES,
    assert_disjoint,
    leaf_value,
    plan,
    policy,
    public_info,
    reserved_rosters,
)
from mb_joint_mechanics_ppo import joint, options
from mb_policy_iteration_eval import SEEDS, SPEC
from mb_residual_preview import save
from mb_rollout_branches import pairing
from vgc_posttrain import ROOT, Match, atomic_rows, batch_obs

from pokemon_rl.expert_iteration import sim_seed
from pokemon_rl.policy import advantages

RUN = ROOT / "runs/sketch5-mb-disagreement-ppo"
OUT = ROOT / "results/sketch5-mb-disagreement-ppo"
TRAIN, PROBE = 256, 32
ARMS = ("parent", "ppo", "ppo-feedback")


def game_path(seed, game):
    return RUN / f"data-{seed}-{game}.pt"


def roster_lock():
    path = OUT / "rosters.json"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "512b8bdb5ab0769035c9f65927fe18b2284158cd6afdc57d69dcb3d6e73956b2"
    )
    spec = json.loads(path.read_text())
    fresh = spec["test_a"] + spec["test_b"]
    assert len(set(fresh)) == 16
    assert_disjoint(SPEC["own_train"] + SPEC["foe_train"] + reserved_rosters(), fresh)
    for file, expected in spec["sha256"].items():
        assert hashlib.sha256((ROOT / file).read_bytes()).hexdigest() == expected
    return spec


@torch.no_grad()
def collect(task):
    seed, game = task
    dest = game_path(seed, game)
    if dest.exists():
        return
    own, foe, side = pairing(seed, 3 * GAMES + game)
    if game % 2:
        own, foe = foe, own
    sim = sim_seed(seed, 4, game)
    prior = public_info(own, foe, seed)[1]
    parent = policy(seed, 2)
    match = Match()
    match.reset(own, foe, sim, side, preview="native")
    rng = torch.Generator().manual_seed(sim + 700_000_000)
    frames, actions, old, values, labels, decisions = [], [], [], [], [], []
    while True:
        raw = match.obs()
        frame = options(parent.base, raw, match.view, seed)
        dist, value, pairs = joint(parent, [frame], temperature=1.0)
        selected = int(torch.multinomial(dist.probs[0], 1, generator=rng))
        greedy = int(dist.probs[0].argmax())
        forecast = plan(parent, batch_obs(raw), match.view, seed, prior, leaf_value(seed, 2))
        target = None
        teacher = None
        if forecast["ids"] is not None:
            assert forecast["worlds"] >= 2 and torch.equal(forecast["pairs"], frame[1])
            agreed_move = (pairs[0] == torch.tensor(forecast["action"])).all(-1).nonzero().flatten()
            assert len(agreed_move) == 1
            teacher = int(agreed_move[0])
            assert teacher in forecast["ids"]
            if greedy != teacher:
                target = ([teacher], torch.ones(1))
        labels.append(target)
        decisions.append((int(match.battle.turn), greedy, teacher, int(forecast["worlds"])))
        actions.append(selected)
        frames.append(frame)
        values.append(value.item())
        old.append(dist.logits[0, selected].item())
        done, reward = match.step(pairs[0, selected].tolist())
        if done:
            break
    v = torch.tensor(values)
    ends = torch.zeros(len(v), dtype=torch.bool)
    ends[-1] = True
    rewards = torch.zeros_like(v)
    rewards[-1] = reward
    adv = advantages(rewards, v, torch.cat((v[1:], v.new_zeros(1))), ends, ends, 0.99, 0.95)
    save(
        dest,
        dict(
            seed=seed,
            game=game,
            sim=sim,
            own=own,
            foe=foe,
            side=side,
            frames=frames,
            actions=actions,
            labels=labels,
            decisions=decisions,
            old=old,
            adv=adv,
            reward=reward,
        ),
    )


def fit_matched(seed):
    fit(seed, game_path=game_path, train=TRAIN, probe_games=PROBE, run=RUN, out=OUT, weight=1.0)
    probe_agreements(seed)


@torch.no_grad()
def probe_agreements(seed):
    rows = []
    for game in range(TRAIN, TRAIN + PROBE):
        data = torch.load(game_path(seed, game), weights_only=False)
        for step, (frame, (_, parent_pick, teacher, _)) in enumerate(
            zip(data["frames"], data["decisions"], strict=True)
        ):
            if teacher is None:
                continue
            picks = {
                arm: int(
                    joint(actor(seed, arm, RUN), [frame], temperature=1.0)[0].probs[0].argmax()
                )
                for arm in ARMS
            }
            assert picks["parent"] == parent_pick
            rows.append(
                dict(
                    seed=seed,
                    game=game,
                    step=step,
                    teacher=teacher,
                    disagreement=int(parent_pick != teacher),
                    **picks,
                )
            )
    atomic_rows(OUT / f"probe-{seed}.csv", rows)


def schedule(spec):
    for seed in SEEDS:
        for i, a in enumerate(spec["test_a"]):
            for j, b in enumerate(spec["test_b"]):
                for direction, (own, foe) in enumerate(((a, b), (b, a))):
                    start = (
                        1_017_000_000 + (seed - 2) * 100_000 + i * 1_000 + j * 20 + direction * 8
                    )
                    yield seed, (i, j, direction, own, foe, start)


def score(task):
    evaluate(task, run=RUN, sim_offset=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "fit", "standalone", "search"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    spec = roster_lock()
    RUN.mkdir(exist_ok=True, parents=True)
    if args.stage == "collect":
        fn, tasks = collect, [(s, g) for g in range(TRAIN + PROBE) for s in SEEDS]
    elif args.stage == "fit":
        fn, tasks = fit_matched, SEEDS
    else:
        fn, tasks = score, [(s, c, args.stage == "search") for s, c in schedule(spec)]
    with ProcessPoolExecutor(
        args.jobs, mp_context=multiprocessing.get_context("spawn"), initializer=setup
    ) as pool:
        for i, _ in enumerate(pool.map(fn, tasks), 1):
            if i % 32 == 0 or i == len(tasks):
                print(args.stage, i, "/", len(tasks), flush=True)


if __name__ == "__main__":
    main()
