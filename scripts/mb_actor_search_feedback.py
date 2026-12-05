"""One on-policy PPO update with joint-command search supervision on training rosters."""

import argparse
import copy
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from mb_actor_distillation import conditionals, loaded, nll
from mb_actor_guided_search import OUT, RUN, select, setup
from mb_opponent_belief import private_prior
from mb_policy_iteration_eval import SEEDS
from mb_public_preview_search import public_fixture
from mb_residual_preview import save
from mb_rollout_branches import pairing
from vgc_posttrain import Match, atomic_rows, batch_obs

from pokemon_rl.policy import advantages

GAMES = 128


def path(seed, game):
    return RUN / "feedback-games" / f"{seed}-{game}.npz"


@torch.no_grad()
def collect(task):
    seed, game = task
    dest = path(seed, game)
    if dest.exists():
        return
    own, foe, side = pairing(seed, game + 48)
    if game % 2:
        own, foe = foe, own
    prior = private_prior(own, public_fixture(own, foe), seed)
    actor, match = loaded(seed), Match()
    sim = 390_000_000 + seed * 1_000_000 + game
    match.reset(own, foe, sim, side, preview="native")
    torch.manual_seed(sim + 8_000_000)
    moves, old, values, labels, annotated, states, masks = [], [], [], [], [], [], []
    done = False
    while not done:
        raw = match.obs()
        obs = batch_obs(raw)
        move, val, lp = actor(obs)
        action = move[0].tolist()
        # Play the sampled action so the log probability is from the behavior policy.
        target, worlds = action, 0
        if (len(moves) + game) % 3 == 0:
            target, _, worlds, _ = select(actor, obs, match.view, seed, prior)
        moves.append(action)
        old.append(lp.item())
        values.append(val.item())
        labels.append(target)
        annotated.append(worlds >= 2)
        states.append(raw["observation"].copy())
        masks.append(raw["action_mask"].copy())
        done, reward = match.step(action)
    v = torch.tensor(values)
    terminal = torch.zeros(len(v), dtype=torch.bool)
    terminal[-1] = True
    rewards = torch.zeros_like(v)
    rewards[-1] = reward
    adv = advantages(rewards, v, torch.cat((v[1:], v.new_zeros(1))), terminal, terminal, 0.99, 0.95)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        observation=states,
        action_mask=masks,
        moves=moves,
        old=np.float32(old),
        advantage=adv.numpy(),
        target=labels,
        annotated=annotated,
        own=Path(own).stem,
        foe=Path(foe).stem,
        side=side,
        sim=sim,
        reward=reward,
    )
    tmp.replace(dest)


def fit(seed):
    dest = RUN / f"feedback-{seed}.pt"
    if dest.exists():
        return
    keys = ("observation", "action_mask", "moves", "old", "advantage", "target", "annotated")
    parts, games = [], []
    for g in range(GAMES):
        with np.load(path(seed, g)) as z:
            parts.append([z[k] for k in keys])
            games.append(
                dict(
                    seed=seed,
                    game=g,
                    own=str(z["own"]),
                    foe=str(z["foe"]),
                    side=str(z["side"]),
                    sim=int(z["sim"]),
                    reward=int(z["reward"]),
                    decisions=len(z["moves"]),
                    search_labels=int(z["annotated"].sum()),
                )
            )
    obs, masks, moves, old, adv, labels, annotated = [
        torch.from_numpy(np.concatenate(x)) for x in zip(*parts, strict=True)
    ]
    assert torch.isfinite(old).all() and annotated.any()
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    parent = loaded(seed)
    model = copy.deepcopy(parent).requires_grad_(True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-5)
    torch.manual_seed(627_000 + seed)
    logs = []
    for epoch in range(3):
        for step, ix in enumerate(torch.randperm(len(moves)).split(32)):
            batch = dict(observation=obs[ix], action_mask=masks[ix])
            _, _, lp, ent = model.decision(batch, action=moves[ix])
            if epoch == step == 0:
                torch.testing.assert_close(lp, old[ix], atol=1e-4, rtol=1e-4)
            ratio = (lp - old[ix]).exp()
            pg = torch.minimum(adv[ix] * ratio, adv[ix] * ratio.clamp(0.8, 1.2)).mean()
            valid = ix[annotated[ix]]
            imitation = pg.new_zeros(())
            if len(valid):
                teacher_batch = dict(observation=obs[valid], action_mask=masks[valid])
                imitation = nll(conditionals(model, teacher_batch, labels[valid]), labels[valid])
            loss = -pg + 0.25 * imitation - 0.005 * ent.mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
            opt.step()
            logs.append(
                dict(
                    seed=seed,
                    epoch=epoch + 1,
                    batch=step,
                    policy_objective=pg.item(),
                    search_nll=imitation.item(),
                    labeled=len(valid),
                    loss=loss.item(),
                )
            )
    assert not torch.equal(parent.base.action_net.weight, model.base.action_net.weight)
    for name, p in model.named_parameters():
        if "vf_features_extractor" in name or "value_net" in name:
            torch.testing.assert_close(p, parent.get_parameter(name), atol=0, rtol=0)
    atomic_rows(OUT / f"feedback-games-{seed}.csv", games)
    atomic_rows(OUT / f"feedback-fit-{seed}.csv", logs)
    save(dest, dict(seed=seed, model=model.state_dict()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    (RUN / "feedback-games").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(
        args.workers, mp_context=multiprocessing.get_context("spawn"), initializer=setup
    ) as pool:
        tasks = [(s, g) for g in range(GAMES) for s in SEEDS]
        for i, _ in enumerate(pool.map(collect, tasks), 1):
            if i % 64 == 0:
                print(i, "/", len(tasks), "training games", flush=True)
        list(pool.map(fit, SEEDS))
    print("Verified four PPO updates with search feedback.", flush=True)
