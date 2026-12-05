"""Fine-tune the existing PPO battle actor on three-turn search decisions on Sketch5."""

import argparse
import copy
import csv
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from eval_mb_bc_planner import released, setup_worker
from mb_opponent_belief import private_prior
from mb_opponent_search import act
from mb_policy_iteration_eval import GAMES, SEEDS, SPEC, decide, schedule
from mb_policy_iteration_eval import OUT as PARENT_OUT
from mb_public_preview_search import public_fixture
from mb_residual_preview import pilot, save
from mb_rollout_branches import pairing
from report_mb_policy_iteration import interval
from vgc_posttrain import ROOT, Match, atomic_rows, batch_obs

RUN = ROOT / "runs/sketch5-mb-actor-distillation"
OUT = ROOT / "results/sketch5-mb-actor-distillation"
TRAIN_GAMES = 48  # Per source checkpoint. Pool all four sources before fitting each actor.
EPOCHS = 6


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def label_file(seed, game):
    return RUN / "labels" / f"{seed}-{game}.npz"


@torch.no_grad()
def collect(task):
    seed, game = task
    dest = label_file(seed, game)
    if dest.exists():
        return
    own, foe, side = pairing(seed, game)
    if game % 2:
        own, foe = foe, own
    prior = private_prior(own, public_fixture(own, foe), seed)
    parent, teacher = pilot(seed), released()
    match = Match()
    sim = 380_000_000 + seed * 1_000_000 + game
    match.reset(own, foe, sim, side, preview="native")
    observations, masks, labels = [], [], []
    done = False
    while not done:
        raw = match.obs()
        obs = batch_obs(raw)
        action = decide(parent, obs, "map", seed)
        target, worlds = act(teacher, obs, match.view, seed, prior, "reply-deep")
        if worlds >= 2:
            observations.append(raw["observation"].copy())
            masks.append(raw["action_mask"].copy())
            labels.append(target)
        done, _ = match.step(action)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        observation=observations,
        action_mask=masks,
        target=labels,
        own=Path(own).stem,
        foe=Path(foe).stem,
        side=side,
        sim=sim,
    )
    tmp.replace(dest)


def data(holdout):
    parts = []
    for seed in SEEDS:
        for game in range(TRAIN_GAMES):
            if (game % 8 == 7) == holdout:
                with np.load(label_file(seed, game)) as record:
                    if len(record["target"]):
                        parts.append([record[k] for k in ("observation", "action_mask", "target")])
    obs, mask, target = [torch.from_numpy(np.concatenate(xs)) for xs in zip(*parts, strict=True)]
    return {"observation": obs, "action_mask": mask}, target.long()


def conditionals(model, obs, actions):
    logits, _ = model.battle_logits(obs)
    masked = model.base.get_dist_from_logits
    first = masked(logits, obs["action_mask"]).distribution[0]
    second = masked(logits, obs["action_mask"], actions[:, :1]).distribution[1]
    return first, second


def nll(dists, actions):
    return -sum(d.log_prob(a) for d, a in zip(dists, actions.T, strict=True)).mean()


@torch.no_grad()
def validation_loss(model, obs, actions):
    total = 0
    for ix in torch.arange(len(actions)).split(32):
        views = {k: v[ix] for k, v in obs.items()}
        total += len(ix) * nll(conditionals(model, views, actions[ix]), actions[ix]).item()
    return total / len(actions)


def fit_actor(seed, parent, actor):
    torch.manual_seed(431000 + seed)
    opt = torch.optim.Adam(actor.parameters(), lr=5e-5)
    obs, target = data(False)
    check, check_target = data(True)
    logs = []
    for epoch in range(EPOCHS + 1):
        if epoch:
            for ix in torch.randperm(len(target)).split(32):
                batch = {k: v[ix] for k, v in obs.items()}
                moves = target[ix]
                with torch.no_grad():
                    reference = conditionals(parent, batch, moves)
                updated = conditionals(actor, batch, moves)
                # Anchor both action distributions, conditioning the second on the teacher's first.
                kl = sum(
                    torch.distributions.kl_divergence(p, q).mean()
                    for p, q in zip(reference, updated, strict=True)
                )
                loss = nll(updated, moves) + 0.5 * kl
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
        logs.append(
            dict(
                seed=seed,
                epoch=epoch,
                examples=len(target),
                diagnostic_examples=len(check_target),
                diagnostic_nll=validation_loss(actor, check, check_target),
            )
        )
    for name, p in actor.named_parameters():
        if "vf_features_extractor" in name or "value_net" in name:
            torch.testing.assert_close(p, parent.get_parameter(name), rtol=0, atol=0)
    return logs


def fit(seed):
    dest = RUN / f"actor-{seed}.pt"
    if dest.exists():
        return
    parent = pilot(seed)
    actor = copy.deepcopy(parent).requires_grad_(True)
    logs = fit_actor(seed, parent, actor)
    assert any(
        not torch.equal(p, q) for p, q in zip(parent.parameters(), actor.parameters(), strict=True)
    )
    atomic_rows(OUT / f"fit-{seed}.csv", logs)
    save(dest, dict(seed=seed, epoch=EPOCHS, model=actor.state_dict()))


@lru_cache(maxsize=4)
def loaded(seed):
    model = copy.deepcopy(pilot(seed))
    ck = torch.load(RUN / f"actor-{seed}.pt", map_location="cpu", weights_only=True)
    assert (ck["seed"], ck["epoch"]) == (seed, EPOCHS)
    model.load_state_dict(ck["model"])
    return model


@lru_cache(maxsize=4)
def baseline(seed):
    return {int(r["sim"]): r for r in table(PARENT_OUT / "scores" / f"validation-map-{seed}.csv")}


@torch.no_grad()
def evaluate(task):
    seed, (i, j, d, own, foe, start) = task
    dest = RUN / "scores" / f"{seed}-{i}-{j}-{d}.csv"
    if dest.exists():
        return
    match = Match()
    rows = []
    for k in range(GAMES):
        sim, side = start + k, ("p1", "p2")[k % 2]
        control = baseline(seed)[sim]

        def play(model):
            match.reset(own, foe, sim, side, preview="native")
            torch.manual_seed(sim + 700_000_000)
            done = False
            while not done:
                a = decide(model, batch_obs(match.obs()), "map", seed)
                done, r = match.step(a)
            return r, match.battle.turn

        if i == j == 0 and k == 0:
            assert play(pilot(seed)) == (int(control["reward"]), int(control["turns"]))
        reward, turns = play(loaded(seed))
        for key, expected in dict(
            i=i,
            j=j,
            direction=d,
            k=k,
            side=side,
            own=Path(own).stem,
            foe=Path(foe).stem,
            lineup=match.lineup,
            opp_lineup=match.opponent.lineup,
            training_seed=seed,
        ).items():
            assert control[key] == str(expected)
        rows.append(dict(**control, tuned_reward=reward, tuned_turns=turns))
    atomic_rows(dest, rows)


def report():
    rows = [r for p in sorted((RUN / "scores").glob("*.csv")) for r in table(p)]
    orig = np.full((4, 4, 8, 2, GAMES), np.nan)
    tuned = orig.copy()
    for r in rows:
        idx = (
            SEEDS.index(int(r["training_seed"])),
            *(int(r[k]) for k in ("i", "j", "direction", "k")),
        )
        assert np.isnan(orig[idx])
        orig[idx], tuned[idx] = (int(r[k]) == 1 for k in ("reward", "tuned_reward"))
    assert np.isfinite(tuned).all() and orig.sum() == 1244
    atomic_rows(OUT / "paired-games.csv", rows)
    summary = []
    for name, x in (("original", orig), ("distilled", tuned), ("difference", tuned - orig)):
        lo, hi = interval(x.mean(3))
        summary.append(
            dict(
                actor=name,
                games=x.size,
                wins_or_gain=int(x.sum()),
                percent=x.mean() * 100,
                lo95=lo,
                hi95=hi,
                seed_percents=" / ".join(f"{y.mean() * 100:.2f}" for y in x),
            )
        )
    atomic_rows(OUT / "summary.csv", summary)
    matrix = []
    for s in SEEDS:
        for g in range(TRAIN_GAMES):
            with np.load(label_file(s, g)) as z:
                matrix.append(
                    dict(
                        source_seed=s,
                        game=g,
                        use="diagnostic" if g % 8 == 7 else "fit",
                        own=str(z["own"]),
                        foe=str(z["foe"]),
                        sim=int(z["sim"]),
                        side=str(z["side"]),
                        labeled_turns=len(z["target"]),
                    )
                )
    atomic_rows(OUT / "training-matchups.csv", matrix)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    train = set(SPEC["own_train"] + SPEC["foe_train"])
    assert train.isdisjoint(SPEC["validation_a"] + SPEC["validation_b"])
    (RUN / "labels").mkdir(parents=True, exist_ok=True)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=setup_worker) as pool:
        for fn, tasks in (
            (collect, [(s, g) for g in range(TRAIN_GAMES) for s in SEEDS]),
            (fit, SEEDS),
            (evaluate, [(s, c) for c in schedule("validation") for s in SEEDS]),
        ):
            for i, _ in enumerate(pool.map(fn, tasks), 1):
                if i % 32 == 0 or i == len(tasks):
                    print(fn.__name__, i, "/", len(tasks), flush=True)
    report()
