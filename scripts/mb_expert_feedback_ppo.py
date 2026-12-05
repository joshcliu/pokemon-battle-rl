"""Matched PPO update from Carol's round-2 policy, with and without planner targets."""

import argparse
import copy
import functools
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from mb_expert_iteration import (
    GAMES,
    TAU,
    assert_disjoint,
    leaf_value,
    plan,
    policy,
    public_info,
    reserved_rosters,
)
from mb_joint_mechanics_ppo import joint, options
from mb_policy_iteration_eval import SEEDS, SPEC, schedule
from mb_residual_preview import save
from mb_rollout_branches import pairing
from vgc_posttrain import ROOT, Match, atomic_rows, batch_obs

from pokemon_rl.expert_iteration import pad_candidates, sim_seed, soft_target
from pokemon_rl.policy import advantages

WEIGHT = float(os.environ.get("PLANNER_PPO_WEIGHT", "0.25"))
if WEIGHT not in (0.25, 1.0):
    raise ValueError("Supported planner feedback weights are 0.25 and 1.0")
STUDY = "expert-feedback-ppo" if WEIGHT == 0.25 else "expert-feedback-ppo-strong"
DATA = ROOT / "runs/expert-feedback-ppo"
RUN = ROOT / "runs" / STUDY
OUT = ROOT / "results" / STUDY
TRAIN = 64
PROBE = 16
REPLICATES = 4
ARMS = ("parent", "ppo", "ppo-feedback")


def setup():
    torch.set_num_threads(1)


def data_file(seed, game):
    return DATA / f"data-{seed}-{game}.pt"


@torch.no_grad()
def collect(task):
    seed, game = task
    dest = data_file(seed, game)
    if dest.exists():
        return
    # New simulator seeds, roster assignments from the training pool.
    own, foe, side = pairing(seed, game + 2 * GAMES)
    if game % 2:
        own, foe = foe, own
    battle_seed = sim_seed(seed, 3, game)
    _, prior = public_info(own, foe, seed)
    parent = policy(seed, 2)
    match = Match()
    match.reset(own, foe, battle_seed, side, preview="native")
    rng = torch.Generator().manual_seed(battle_seed + 700_000_000)
    frames, actions, old, values, labels = [], [], [], [], []
    while True:
        raw = match.obs()
        frame = options(parent.base, raw, match.view, seed)
        dist, val, commands = joint(parent, [frame], temperature=1.0)
        action = torch.multinomial(dist.probs[0], 1, generator=rng).item()
        label = None
        if (len(frames) + game) % 3 == 0:
            teacher = plan(parent, batch_obs(raw), match.view, seed, prior, leaf_value(seed, 2))
            if teacher["ids"] is not None:
                assert torch.equal(teacher["pairs"], frame[1])
                label = (teacher["ids"], soft_target(teacher["values"], teacher["gap"], TAU))
        frames.append(frame)
        actions.append(action)
        old.append(dist.logits[0, action].item())
        values.append(val.item())
        labels.append(label)
        done, reward = match.step(commands[0, action].tolist())
        if done:
            break
    v = torch.tensor(values)
    ends = torch.zeros(len(v), dtype=torch.bool)
    ends[-1] = True
    rewards = torch.zeros_like(v)
    rewards[-1] = reward
    adv = advantages(rewards, v, torch.cat((v[1:], v.new_zeros(1))), ends, ends, 0.99, 0.95)
    save(dest, dict(frames=frames, actions=actions, labels=labels, old=old, adv=adv, reward=reward))


def teacher_loss(logp, labels):
    selected = [i for i, target in enumerate(labels) if target is not None]
    if not selected:
        return logp.new_zeros(()), 0
    ids, targets = zip(*(labels[i] for i in selected), strict=True)
    idx, weights = pad_candidates(ids, targets, max(map(len, ids)))
    predicted = logp[selected].gather(1, idx)
    return -(weights * predicted.masked_fill(weights == 0, 0)).sum(1).mean(), len(selected)


@torch.no_grad()
def probe(model, games):
    loss, correct, n = 0.0, 0, 0
    for game in games:
        for frame, label in zip(game["frames"], game["labels"], strict=True):
            if label is None:
                continue
            dist, _, _ = joint(model, [frame], temperature=1.0)
            loss += teacher_loss(dist.logits, [label])[0].item()
            correct += int(dist.logits[0].argmax().item() == label[0][label[1].argmax().item()])
            n += 1
    assert n > 0
    return dict(probe_labels=n, probe_ce=loss / n, probe_agreement=correct / n)


def fit(
    seed, *, game_path=data_file, train=TRAIN, probe_games=PROBE, run=RUN, out=OUT, weight=WEIGHT
):
    all_games = [
        torch.load(game_path(seed, g), weights_only=False) for g in range(train + probe_games)
    ]
    games, held = all_games[:train], all_games[train:]
    frames = [f for g in games for f in g["frames"]]
    labels = [label for g in games for label in g["labels"]]
    actions = torch.tensor([a for g in games for a in g["actions"]])
    old = torch.tensor([lp for g in games for lp in g["old"]])
    adv = torch.cat([g["adv"] for g in games])
    adv = (adv - adv.mean()) / adv.std().clamp_min(1e-6)
    parent = policy(seed, 2)
    rows = []
    for arm in ARMS:
        model = copy.deepcopy(parent)
        if arm != "parent":
            model.requires_grad_(True)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
            rng = torch.Generator().manual_seed(627000 + seed)
            for epoch in range(3):
                for batch, ix in enumerate(torch.randperm(len(frames), generator=rng).split(32)):
                    dist, _, _ = joint(model, [frames[i] for i in ix], temperature=1.0)
                    lp = dist.log_prob(actions[ix])
                    if epoch == 0 and batch == 0:
                        torch.testing.assert_close(lp.detach(), old[ix], atol=1e-4, rtol=1e-4)
                    ratio = (lp - old[ix]).exp()
                    gain = torch.minimum(adv[ix] * ratio, adv[ix] * ratio.clamp(0.8, 1.2))
                    loss = -gain.mean() - 0.005 * dist.entropy().mean()
                    if arm == "ppo-feedback":
                        loss = loss + weight * teacher_loss(dist.logits, [labels[i] for i in ix])[0]
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
                    optimizer.step()
            assert not torch.equal(parent.base.action_net.weight, model.base.action_net.weight)
            save(run / f"{arm}-{seed}.pt", model.state_dict())
        rows.append(
            dict(
                seed=seed,
                arm=arm,
                train_games=len(games),
                train_decisions=len(frames),
                train_labels=sum(label is not None for label in labels),
                probe_games=len(held),
                **probe(model, held),
            )
        )
    atomic_rows(out / f"fit-{seed}.csv", rows)


@functools.lru_cache(maxsize=12)
def actor(seed, arm, run=RUN):
    model = policy(seed, 2)
    if arm == "parent":
        return model
    model = copy.deepcopy(model)
    model.load_state_dict(torch.load(run / f"{arm}-{seed}.pt", weights_only=True))
    return model


@torch.no_grad()
def evaluate(task, *, run=RUN, sim_offset=19_000_000):
    seed, cell, search = task
    i, j, direction, own, foe, start = cell
    mode = "search" if search else "greedy"
    dest = run / f"eval-{mode}-{seed}-{i}-{j}-{direction}.csv"
    if dest.exists():
        return
    prior = public_info(own, foe, seed)[1] if search else None
    match = Match()
    rows = []
    for k in range(2 if search else REPLICATES):
        side = ("p1", "p2")[k % 2]
        # Fresh simulator seeds on the published development teams.
        sim = start + sim_offset + k
        for arm in ARMS:
            model = actor(seed, arm, run)
            match.reset(own, foe, sim, side, preview="native")
            while True:
                raw = match.obs()
                if search:
                    choice = plan(
                        model, batch_obs(raw), match.view, seed, prior, leaf_value(seed, 2)
                    )["action"]
                else:
                    frame = options(model.base, raw, match.view, seed)
                    dist, _, pairs = joint(model, [frame], temperature=1.0)
                    choice = pairs[0, dist.logits[0].argmax()].tolist()
                done, reward = match.step(choice)
                if done:
                    break
            rows.append(
                dict(
                    seed=seed,
                    i=i,
                    j=j,
                    direction=direction,
                    replicate=k,
                    side=side,
                    sim=sim,
                    own=Path(own).stem,
                    foe=Path(foe).stem,
                    arm=arm,
                    deployment=mode,
                    lineup=match.lineup,
                    opp_lineup=match.opponent.lineup,
                    reward=reward,
                    turns=match.battle.turn,
                )
            )
        assert len({(r["lineup"], r["opp_lineup"]) for r in rows[-len(ARMS) :]}) == 1
    atomic_rows(dest, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "fit", "evaluate"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--search", action="store_true", help="Evaluate the same actors with round-2 search."
    )
    args = parser.parse_args()
    assert_disjoint(SPEC["own_train"] + SPEC["foe_train"], reserved_rosters())
    RUN.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = {
        "collect": (collect, [(s, g) for g in range(TRAIN + PROBE) for s in SEEDS]),
        "fit": (fit, SEEDS),
        "evaluate": (
            evaluate,
            [(s, c, args.search) for c in schedule("validation") for s in SEEDS],
        ),
    }
    fn, queue = tasks[args.stage]
    with ProcessPoolExecutor(
        args.jobs, mp_context=multiprocessing.get_context("spawn"), initializer=setup
    ) as pool:
        for i, _ in enumerate(pool.map(fn, queue), 1):
            if i % 16 == 0 or i == len(queue):
                print(args.stage, i, "/", len(queue), flush=True)
