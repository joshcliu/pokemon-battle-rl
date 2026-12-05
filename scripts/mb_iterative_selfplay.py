"""PPO against successive snapshots or the same frozen parent, starting at distillation."""

import argparse
import copy
import hashlib
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import torch
from mb_actor_distillation import baseline, loaded
from mb_actor_guided_search import select, setup
from mb_group_battle_ppo import PopulationMatch
from mb_opponent_belief import private_prior
from mb_policy import update_ppo
from mb_policy_iteration_eval import GAMES, SEEDS, decide, schedule
from mb_public_preview_search import public_fixture
from mb_residual_preview import save
from mb_rollout_branches import pairing
from mb_roster_ppo import batch
from vgc_posttrain import ROOT, Match, atomic_rows, batch_obs

RUN = ROOT / "runs/sketch5-mb-iterative-selfplay"
OUT = ROOT / "results/sketch5-mb-iterative-selfplay"
ARMS = ("fixed", "rolling")
GENERATIONS, UPDATES, STREAMS = 4, 16, 4


def stage(arm, seed, generation):
    tag = "common" if generation == 1 else arm
    return RUN / f"{tag}-{seed}-g{generation}.pt"


def digest(model):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def train_stage(task):
    arm, seed, generation = task
    dest = stage(arm, seed, generation)
    if dest.exists():
        return
    parent = loaded(seed)
    learner = copy.deepcopy(parent).eval().requires_grad_(True)
    opt = torch.optim.Adam(learner.parameters(), lr=2e-5, eps=1e-5)
    if generation > 1:
        ck = torch.load(stage(arm, seed, generation - 1), weights_only=True, map_location="cpu")
        assert ck["generation"] == generation - 1 and ck["seed"] == seed
        learner.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        assert digest(learner) == ck["model_hash"]
    rival = copy.deepcopy(learner if arm == "rolling" else parent).eval().requires_grad_(False)
    rival_hash = digest(rival)
    start_hash = digest(learner)
    epoch_seed = 330_000_000 + 1_000_000 * seed + 10_000 * generation
    torch.manual_seed(epoch_seed)
    sampling = torch.Generator().manual_seed(epoch_seed + 1234)
    matches = [PopulationMatch() for _ in range(STREAMS)]
    for m in matches:
        m.opponent_policy(rival)
    episodes, logs = [], []

    def reset(m):
        index = len(episodes)
        own, foe, side = pairing(seed, 2240 * (generation - 1) + index)
        if index % 4 in (1, 2):
            own, foe = foe, own
        m.reset(own, foe, epoch_seed + index, side, preview="native")
        episodes.append(
            dict(
                sim=m.seed,
                own=Path(own).stem,
                foe=Path(foe).stem,
                side=side,
                lineup=m.lineup,
                opp_lineup=m.opponent.lineup,
                reward="",
            )
        )
        return index

    try:
        current = [reset(m) for m in matches]
        for update in range(1, UPDATES + 1):
            data, actions, logp, values, rewards, dones = [], [], [], [], [], []
            with torch.no_grad():
                for _ in range(256 // STREAMS):
                    observations = [m.obs() for m in matches]
                    a, v, lp = learner(batch(observations))
                    data.extend(observations)
                    actions.extend(a.unbind())
                    values.extend(v.tolist())
                    logp.extend(lp.tolist())
                    for i, (m, action) in enumerate(zip(matches, a.tolist(), strict=True)):
                        done, reward = m.step(action)
                        rewards.append(reward)
                        dones.append(done)
                        if done:
                            episodes[current[i]]["reward"] = reward
                            current[i] = reset(m)
                tail = learner.base.predict_values(batch([m.obs() for m in matches])).flatten()
            loss = update_ppo(
                learner,
                opt,
                sampling,
                data,
                actions,
                logp,
                values,
                rewards,
                dones,
                tail,
                streams=STREAMS,
            )
            logs.append(
                dict(
                    update=update,
                    steps=256 * update,
                    finished=sum(dones),
                    wins=rewards.count(1),
                    draws=sum(dones) - sum(abs(r) for r in rewards),
                    loss=loss,
                )
            )
            if update in (1, 8, 16):
                print(dest.stem, "update", update, flush=True)
        model_hash = digest(learner)
        assert start_hash != model_hash
        atomic_rows(OUT / "training" / f"{dest.stem}-updates.csv", logs)
        atomic_rows(OUT / "training" / f"{dest.stem}-games.csv", episodes)
        atomic_rows(
            OUT / "training" / f"{dest.stem}-lineage.csv",
            [
                dict(
                    seed=seed,
                    generation=generation,
                    start_hash=start_hash,
                    opponent_hash=rival_hash,
                    model_hash=model_hash,
                )
            ],
        )
        save(
            dest,
            dict(
                seed=seed,
                generation=generation,
                model=learner.state_dict(),
                optimizer=opt.state_dict(),
                model_hash=model_hash,
            ),
        )
    finally:
        for m in matches:
            m.battle.close()


@lru_cache(maxsize=8)
def final_actor(arm, seed):
    ck = torch.load(stage(arm, seed, GENERATIONS), weights_only=True, map_location="cpu")
    model = copy.deepcopy(loaded(seed)).eval().requires_grad_(False)
    model.load_state_dict(ck["model"])
    assert digest(model) == ck["model_hash"]
    return model


@torch.no_grad()
def evaluate(task):
    arm, seed, (i, j, direction, own, foe, start) = task
    path = RUN / "scores" / f"{arm}-{seed}-{i}-{j}-{direction}.csv"
    if path.exists():
        return
    model = final_actor(arm, seed)
    prior = private_prior(own, public_fixture(own, foe), seed)
    match = Match()
    rows = []
    for k in range(GAMES):
        sim, side = start + k, ("p1", "p2")[k % 2]
        ref = baseline(seed)[sim]
        row = dict(
            arm=arm,
            training_seed=seed,
            i=i,
            j=j,
            direction=direction,
            k=k,
            sim=sim,
            side=side,
            own=Path(own).stem,
            foe=Path(foe).stem,
        )
        for key in ("alone_reward", "reward"):
            match.reset(own, foe, sim, side, preview="native")
            row.update(lineup=match.lineup, opp_lineup=match.opponent.lineup)
            assert all(str(row[x]) == ref[x] for x in row if x in ref and x != "reward")
            torch.manual_seed(sim + 700_000_000)
            done = False
            while not done:
                obs = batch_obs(match.obs())
                if key == "alone_reward":
                    action = decide(model, obs, "map", seed)
                else:
                    action = select(model, obs, match.view, seed, prior)[0]
                done, reward = match.step(action)
            row[key] = reward
        rows.append(row)
    atomic_rows(path, rows)


@torch.no_grad()
def versus(task):
    seed, (i, j, direction, own, foe, start) = task
    path = RUN / "versus" / f"{seed}-{i}-{j}-{direction}.csv"
    if path.exists():
        return
    match = PopulationMatch()
    rows = []
    try:
        for k in range(2):
            sim, side = start + k, ("p1", "p2")[k]
            ref = baseline(seed)[sim]
            for arm, rival in (("rolling", "fixed"), ("fixed", "rolling")):
                actor, other = final_actor(arm, seed), final_actor(rival, seed)

                def opponent_map(obs):
                    return (torch.tensor([decide(other, obs, "map", seed)]),)

                match.opponent_policy(opponent_map)
                match.reset(own, foe, sim, side, preview="native")
                assert (match.lineup, match.opponent.lineup) == (ref["lineup"], ref["opp_lineup"])
                done = False
                while not done:
                    action = decide(actor, batch_obs(match.obs()), "map", seed)
                    done, reward = match.step(action)
                rows.append(
                    dict(
                        arm=arm,
                        training_seed=seed,
                        i=i,
                        j=j,
                        direction=direction,
                        k=k,
                        sim=sim,
                        side=side,
                        own=Path(own).stem,
                        foe=Path(foe).stem,
                        lineup=match.lineup,
                        opp_lineup=match.opponent.lineup,
                        rolling_reward=reward if arm == "rolling" else -reward,
                    )
                )
    finally:
        match.battle.close()
    atomic_rows(path, rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train", "evaluate", "versus"))
    p.add_argument("--workers", type=int, required=True)
    args = p.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(
        args.workers, mp_context=multiprocessing.get_context("spawn"), initializer=setup
    ) as pool:
        if args.mode == "train":
            for generation in range(1, GENERATIONS + 1):
                arms = ("fixed",) if generation == 1 else ARMS
                list(pool.map(train_stage, [(a, s, generation) for s in SEEDS for a in arms]))
                print("Finished generation", generation, flush=True)
        elif args.mode == "evaluate":
            tasks = [(a, s, c) for c in schedule("validation") for a in ARMS for s in SEEDS]
            for n, _ in enumerate(pool.map(evaluate, tasks), 1):
                if n % 32 == 0:
                    print(n, "/", len(tasks), "evaluation batches", flush=True)
        else:
            list(pool.map(versus, [(s, c) for c in schedule("validation") for s in SEEDS]))
            print("Finished mirrored head-to-head games", flush=True)


if __name__ == "__main__":
    main()
