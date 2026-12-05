"""Compare PPO battle actors under a fixed, actor-only proposal rule and three-turn search."""

import argparse
import copy
import gzip
import multiprocessing
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from mb_actor_distillation import OUT as DISTILL
from mb_actor_distillation import baseline, data, fit_actor, loaded, table
from mb_midgame_plan import backed_up_values, projection, valid, value
from mb_opening_planner import text_choice
from mb_opponent_belief import private_prior, public_beliefs
from mb_opponent_search import CONFIGS, engine
from mb_policy_iteration_eval import GAMES, SEEDS, distribution, schedule
from mb_public_preview_search import public_fixture
from mb_residual_preview import pilot, save
from report_mb_policy_iteration import interval
from run_mb_itemless_confirmation import install
from vgc_posttrain import ROOT, Match, atomic_rows, batch_obs

RUN = ROOT / "runs/sketch5-mb-actor-guided-search"
OUT = ROOT / "results/sketch5-mb-actor-guided-search"
ARMS = ("original", "distilled", "one-layer")
WIDTH, WORLDS, WEIGHTS = CONFIGS["reply-deep"]
TIE = 0.01


def small_actor(seed):
    model = copy.deepcopy(pilot(seed))
    encoder = model.base.pi_features_extractor.pokemon_encoder
    assert encoder.num_layers == len(encoder.layers) == 3
    encoder.layers = encoder.layers[:1]
    encoder.num_layers = 1
    return model


def actor_parameters(model):
    modules = (
        model.base.pi_features_extractor,
        model.base.mlp_extractor.policy_net,
        model.base.action_net,
        model.router,
        model.experts,
    )
    return sum(p.numel() for module in modules for p in module.parameters())


def fit_small(seed):
    path = RUN / f"one-layer-{seed}.pt"
    if path.exists():
        return
    parent = pilot(seed)
    actor = small_actor(seed).requires_grad_(True)
    logs = fit_actor(seed, parent, actor)
    for row in logs:
        row.update(
            actor_parameters=actor_parameters(actor),
            original_actor_parameters=actor_parameters(parent),
        )
    atomic_rows(OUT / f"one-layer-fit-{seed}.csv", logs)
    save(path, dict(seed=seed, model=actor.state_dict()))


@lru_cache(maxsize=16)
def policy(arm, seed):
    if arm == "original":
        return pilot(seed)
    if arm == "distilled":
        return loaded(seed)
    if arm not in ("one-layer", "feedback"):
        raise ValueError(arm)
    model = small_actor(seed) if arm == "one-layer" else copy.deepcopy(loaded(seed))
    ck = torch.load(RUN / f"{arm}-{seed}.pt", weights_only=True, map_location="cpu")
    assert ck["seed"] == seed
    model.load_state_dict(ck["model"])
    return model


@torch.no_grad()
def select(model, obs, view, seed, prior):
    pairs, logp = distribution(model, obs)
    ids = logp.argsort(descending=True, stable=True)[:WIDTH]
    shortlist = pairs[ids].tolist()
    if len(shortlist) < 2 or any(view.force_switch):
        return shortlist[0], 1, 0, 0
    pos = projection(view)
    if not valid(pos):
        return shortlist[0], 1, 0, 0
    beliefs = public_beliefs(view, pos, prior, WORLDS)
    orders = [text_choice(view, a).removeprefix("/choose ") for a in shortlist]
    worlds = engine().forecast(pos, orders, beliefs, len(WEIGHTS))
    if len(worlds) < 2:
        return shortlist[0], 1, len(worlds), len(shortlist)
    scores = backed_up_values(worlds, value(seed), len(WEIGHTS)) @ WEIGHTS
    assert len(scores) == len(ids) and np.isfinite(scores).all()
    # The list is in actor order. Prefer the actor whenever forecasts are close.
    rank = int(np.flatnonzero(scores >= scores.max() - TIE)[0])
    return shortlist[rank], rank + 1, len(worlds), len(shortlist)


@lru_cache(maxsize=4)
def tuned_games(seed):
    return {
        int(r["sim"]): r
        for r in table(DISTILL / "paired-games.csv")
        if int(r["training_seed"]) == seed
    }


def score_file(arm, seed, cell):
    i, j, d, *_ = cell
    return RUN / "scores" / f"{arm}-{seed}-{i}-{j}-{d}.csv"


@torch.no_grad()
def evaluate(task):
    arm, seed, cell = task
    dest = score_file(arm, seed, cell)
    if dest.exists():
        return
    i, j, d, own, foe, start = cell
    actor = policy(arm, seed)
    prior = private_prior(own, public_fixture(own, foe), seed)
    match = Match()
    results = []
    for k in range(GAMES):
        sim, side = start + k, ("p1", "p2")[k % 2]
        reference = baseline(seed)[sim]

        def reset():
            match.reset(own, foe, sim, side, preview="native")
            torch.manual_seed(sim + 700_000_000)
            for key, actual in dict(
                own=Path(own).stem,
                foe=Path(foe).stem,
                side=side,
                lineup=match.lineup,
                opp_lineup=match.opponent.lineup,
            ).items():
                assert reference[key] == actual

        reset()
        done = False
        decisions = searched = overrides = worlds = branches = rank_sum = attempted = 0
        while not done:
            action, rank, n, candidates = select(
                actor, batch_obs(match.obs()), match.view, seed, prior
            )
            decisions += 1
            attempted += int(candidates > 0)
            worlds += n
            branches += n * candidates
            if n >= 2:
                searched += 1
                overrides += int(rank > 1)
                rank_sum += rank
            done, reward = match.step(action)
        turns = match.battle.turn
        if arm in ("one-layer", "feedback"):
            reset()
            done = False
            while not done:
                pairs, lp = distribution(actor, batch_obs(match.obs()))
                done, alone = match.step(pairs[lp.argmax()].tolist())
        elif arm == "original":
            alone = int(reference["reward"])
        else:
            alone = int(tuned_games(seed)[sim]["tuned_reward"])
        results.append(
            dict(
                arm=arm,
                training_seed=seed,
                i=i,
                j=j,
                direction=d,
                k=k,
                own=Path(own).stem,
                foe=Path(foe).stem,
                sim=sim,
                side=side,
                lineup=reference["lineup"],
                opp_lineup=reference["opp_lineup"],
                reward=reward,
                alone_reward=alone,
                turns=turns,
                decisions=decisions,
                attempted=attempted,
                searched=searched,
                overrides=overrides,
                rank_sum=rank_sum,
                worlds=worlds,
                evaluated_branches=branches,
            )
        )
    atomic_rows(dest, results)


def setup():
    torch.set_num_threads(1)
    install()


def run(workers, arms):
    RUN.mkdir(parents=True, exist_ok=True)
    cells = list(schedule("validation"))
    tasks = [
        (a, s, c) for c in cells for s in SEEDS for a in arms if not score_file(a, s, c).exists()
    ]
    random.Random(714231).shuffle(tasks)
    with ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn"), initializer=setup
    ) as pool:
        list(pool.map(fit_small, SEEDS))
        print("Verified four smaller checkpoints.", flush=True)
        futures = [pool.submit(evaluate, task) for task in tasks]
        for i, f in enumerate(as_completed(futures), 1):
            f.result()
            if i % 32 == 0 or i == len(futures):
                print(i, "/", len(futures), "evaluation batches", flush=True)


@torch.no_grad()
def audit_shortlists(arms):
    # These earlier diagnostic games were excluded from fitting. Each actor sees
    # exactly the same boards and the same independent BC-planner decision.
    observations, targets = data(True)
    rows = []
    for arm in arms:
        for seed in SEEDS:
            actor = policy(arm, seed)
            ranks = []
            for i, target in enumerate(targets):
                obs = {k: v[i : i + 1] for k, v in observations.items()}
                pairs, lp = distribution(actor, obs)
                ordered = pairs[lp.argsort(descending=True, stable=True)]
                (rank,) = (ordered == target).all(1).nonzero().flatten().tolist()
                ranks.append(rank + 1)
            ranks = np.asarray(ranks)
            rows.append(
                dict(
                    arm=arm,
                    seed=seed,
                    positions=len(ranks),
                    top1=int((ranks == 1).sum()),
                    top8=int((ranks <= WIDTH).sum()),
                    median_rank=float(np.median(ranks)),
                )
            )
    atomic_rows(OUT / "shortlist-audit.csv", rows)


def report(arms):
    wins, alone_wins, summary, pairing, by_team, diagnostics = {}, {}, [], {}, [], []
    output = []
    for arm in arms:
        arr = np.full((len(SEEDS), 4, 8, 2, GAMES), np.nan)
        alone = arr.copy()
        rows = []
        for s in SEEDS:
            for c in schedule("validation"):
                batch = table(score_file(arm, s, c))
                assert len(batch) == GAMES
                for k, r in enumerate(batch):
                    i, j, d, own, foe, start = c
                    assert [
                        int(r[x]) for x in ("training_seed", "i", "j", "direction", "k", "sim")
                    ] == [s, i, j, d, k, start + k]
                    assert (r["arm"], r["own"], r["foe"], r["side"]) == (
                        arm,
                        Path(own).stem,
                        Path(foe).stem,
                        ("p1", "p2")[k % 2],
                    )
                    idx = SEEDS.index(s), i, j, d, k
                    fixed = (r["lineup"], r["opp_lineup"])
                    assert np.isnan(arr[idx]) and pairing.setdefault(idx, fixed) == fixed
                    assert r["reward"] in ("-1", "0", "1") and r["alone_reward"] in ("-1", "0", "1")
                    arr[idx] = r["reward"] == "1"
                    alone[idx] = r["alone_reward"] == "1"
                    rows.append(r)
        assert np.isfinite(arr).all() and np.isfinite(alone).all()
        wins[arm], alone_wins[arm] = arr, alone
        output.extend(rows)
        totals = {
            key: sum(int(r[key]) for r in rows)
            for key in (
                "decisions",
                "attempted",
                "searched",
                "overrides",
                "rank_sum",
                "worlds",
                "evaluated_branches",
            )
        }
        diagnostics.append(
            dict(
                arm=arm,
                **totals,
                actor_top1_pct=100 * (1 - totals["overrides"] / totals["searched"]),
            )
        )
        for team in sorted({r["own"] for r in rows}):
            subset = [r for r in rows if r["own"] == team]
            by_team.append(
                dict(
                    arm=arm,
                    team=team,
                    games=len(subset),
                    wins=sum(r["reward"] == "1" for r in subset),
                )
            )
    assert int(alone_wins["original"].sum()) == 1244 and int(alone_wins["distilled"].sum()) == 1273
    rows = [(a, x) for a, x in wins.items()]
    rows += [(f"{a} alone", x) for a, x in alone_wins.items()]
    rows += [(f"{a} search minus alone", x - alone_wins[a]) for a, x in wins.items()]
    rows += [
        (f"{a} minus {b}", wins[a] - wins[b])
        for a, b in (
            ("distilled", "original"),
            ("distilled", "one-layer"),
            ("original", "one-layer"),
        )
    ]
    if "feedback" in arms:
        rows.extend((f"feedback minus {arm}", wins["feedback"] - wins[arm]) for arm in ARMS)
    for name, x in rows:
        lo, hi = interval(x.mean(axis=3))
        summary.append(
            dict(
                method_or_contrast=name,
                games=x.size,
                wins_or_difference=int(x.sum()),
                percent=x.mean() * 100,
                lo95=lo,
                hi95=hi,
                seed_percent=" / ".join(f"{e.mean() * 100:.2f}" for e in x),
            )
        )
    atomic_rows(OUT / "summary.csv", summary)
    atomic_rows(OUT / "search-diagnostics.csv", diagnostics)
    atomic_rows(OUT / "per-team.csv", by_team)
    tmp = OUT / "games.csv"
    atomic_rows(tmp, output)
    tmp.with_suffix(".csv.gz").write_bytes(gzip.compress(tmp.read_bytes(), mtime=0))
    tmp.unlink()
    audit_shortlists(arms)
    print(summary[:3], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--include-feedback", action="store_true")
    args = p.parse_args()
    arms = (*ARMS, "feedback") if args.include_feedback else ARMS
    run(args.workers, arms)
    report(arms)
