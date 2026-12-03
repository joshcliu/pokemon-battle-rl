"""Expert iteration: distill the three-step reply planner into its battle policy and refit its value.

Round r uses teacher (policy r, leaf value r); round 0 is the frozen reply-deep planner.
`collect` plays training-roster games with that teacher and records, at each searched
decision, the planner's backed-up value for all eight candidates. `train` then fits
policy r+1 to those preferences (all rounds so far, anchored to policy r) and refits the
23-feature leaf value on the planner's own games, keeping the old one unless it loses on
held-out games. `evaluate` scores the planner and the student alone on the development
matrix only. There is no confirmation stage here: a fresh reserved roster set must be
drawn and frozen before any final test.

Run on Sketch5 from the project checkout, for example:
    .venv/bin/python -u scripts/mb_expert_iteration.py check
    .venv/bin/python -u scripts/mb_expert_iteration.py collect --round 0 --jobs 8
    .venv/bin/python -u scripts/mb_expert_iteration.py train --round 0
    .venv/bin/python -u scripts/mb_expert_iteration.py evaluate --round 1 --kind planner
    .venv/bin/python -u scripts/mb_expert_iteration.py evaluate --round 1 --kind student
    .venv/bin/python -u scripts/mb_expert_iteration.py summarize
"""

import argparse
import copy
import csv
import functools
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from mb_endgame_value import regress
from mb_joint_mechanics_ppo import joint, options
from mb_mechanics_es import fitted, mechanics
from mb_midgame_plan import backed_up_values, features, projection, valid, value
from mb_opening_planner import text_choice
from mb_opponent_belief import private_prior, public_beliefs
from mb_opponent_search import CONFIGS, act, engine
from mb_policy_iteration_eval import SEEDS, SPEC, distribution, schedule, verify
from mb_public_policy_search import optimize
from mb_public_preview_search import public_fixture, public_sets
from mb_residual_preview import pilot, save
from mb_rollout_branches import pairing
from mb_roster_ppo import create_model
from torch import nn
from vgc_posttrain import ROOT, Match, atomic_rows, batch_obs

from pokemon_rl.expert_iteration import (
    assert_disjoint,
    distill_loss,
    in_holdout,
    pad_candidates,
    sim_seed,
    soft_target,
    weighted_brier,
)

MODE = "reply-deep"
OUT = ROOT / "results/sketch5-mb-expert-iteration"
RUN = ROOT / "runs/sketch5-mb-expert-iteration"
SEARCH = ROOT / "results/sketch5-mb-opponent-search"

GAMES = 2048  # training games per seed per round
SHARD = 32
EXPLORE = 0.25  # play a student sample instead of the planner's command
PEER = 0.25  # games against another seed's current policy instead of released BC
TAU = 0.05  # target temperature on win-probability differences
KL_WEIGHT = 0.1
EPOCHS = 4
BATCH = 64
LR = 1e-4
POLICY_HOLDOUT = 0.1
VALUE_HOLDOUT = 0.2
EVAL_GAMES = 8
STRICT_REPLAY = False
BEST_EPOCH = False


def reserved_rosters():
    search = json.loads((SEARCH / "protocol.json").read_text())
    keys = ("validation_a", "validation_b", "confirmation_a", "confirmation_b")
    teams = [t for k in keys for t in SPEC[k]]
    keys = ("development_a", "development_b", "confirmation_a", "confirmation_b")
    teams += [t for k in keys for t in search[k]]
    third = OUT / "protocol.json"  # expert-iteration test pool, once drawn
    if third.exists():
        teams += [
            t
            for k in ("confirmation_a", "confirmation_b")
            for t in json.loads(third.read_text())[k]
        ]
    return teams


def round_dir(rnd):
    return RUN / f"round-{rnd}"


@functools.lru_cache(maxsize=8)
def policy(seed, rnd):
    if rnd == 0:
        return pilot(seed)
    ck = torch.load(round_dir(rnd) / f"policy-{seed}.pt", map_location="cpu", weights_only=True)
    assert (ck["seed"], ck["round"]) == (seed, rnd)
    m = create_model("moe")
    m.load_state_dict(ck["model"])
    m.collect_routes = False
    return m.eval().requires_grad_(False)


@functools.lru_cache(maxsize=8)
def leaf_value(seed, rnd):
    if rnd == 0:
        return value(seed)
    return np.load(round_dir(rnd) / f"value-{seed}.npy")


@functools.lru_cache(maxsize=256)
def public_info(own, foe, seed):
    # Must run before a match is reset: it reuses the shared simulator.
    public = public_fixture(own, foe)
    return public, private_prior(own, public, seed)


def prior_scores(model, obs, view, seed):
    pairs, logp = distribution(model, obs)
    return pairs, logp.numpy() + mechanics(view, pairs) @ fitted(seed)


@torch.no_grad()
def plan(model, obs, view, seed, prior, beta):
    """Reply-deep search from `mb_opponent_search.act`, also returning every candidate's value.

    With round-0 inputs the chosen command must equal `act(..., "reply-deep")`; `check` asserts it.
    """
    width, n, weights = CONFIGS[MODE]
    pairs, logp = distribution(model, obs)
    phi = mechanics(view, pairs)
    scores = logp.numpy() + phi @ fitted(seed)
    ranked = scores.argsort()[::-1].tolist()
    none = dict(action=pairs[ranked[0]].tolist(), pairs=pairs, ids=None, worlds=0)
    if len(pairs) < 2 or any(view.force_switch):
        return none
    pos = projection(view)
    if not valid(pos):
        return none
    ids = list(dict.fromkeys([ranked[0], int(logp.argmax()), int(phi[:, 0].argmax()), *ranked]))[:4]
    acts = pairs.numpy()
    while len(ids) < min(width, len(ranked)):
        distance = (acts[:, None, :] != acts[ids][None, :, :]).sum(2).min(1)
        diverse = scores + 0.8 * distance
        diverse[ids] = -np.inf
        ids.append(int(diverse.argmax()))
    orders = [text_choice(view, acts[j].tolist()).removeprefix("/choose ") for j in ids]
    worlds = engine().forecast(pos, orders, public_beliefs(view, pos, prior, n), len(weights))
    if len(worlds) < 2:
        return {**none, "worlds": len(worlds)}
    values = backed_up_values(worlds, beta, len(weights)) @ weights
    gap = 0.025 * (scores[ids] - scores[ids[0]])
    best = int((values + gap).argmax())
    return dict(
        action=acts[ids[best]].tolist(),
        pairs=pairs,
        ids=ids,
        values=values,
        gap=gap,
        worlds=len(worlds),
    )


def peer_seed(seed):
    return SEEDS[(SEEDS.index(seed) + 1) % len(SEEDS)]


def peer_match(seed, rnd):
    """A match whose opponent plays another seed's current policy (sampled, native preview)."""
    from poke_env.environment import DoublesEnv

    match = Match()
    match.opponent = copy.copy(match.opponent)
    match.opponent.generator = torch.Generator()
    other = policy(peer_seed(seed), rnd)

    def rival(view):
        raw = match.player.embed_battle(view, fake_rating=2000)
        mask = np.asarray(DoublesEnv.get_action_mask(view), dtype=np.int8)
        chosen = match.opponent.sample(other, batch_obs(dict(observation=raw, action_mask=mask)))
        return DoublesEnv.action_to_order(
            chosen[0][0].numpy(), view, strict=True
        ).message.removeprefix("/choose ")

    match.opponent.order = rival
    return match


@torch.no_grad()
def collect(task):
    seed, rnd, shard = task
    dest = round_dir(rnd) / "data" / f"seed-{seed}" / f"{shard:03}.pt"
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    model, beta = policy(seed, rnd), leaf_value(seed, rnd)
    matches = {}
    labels, vx, vy, vg, games = [], [], [], [], []
    for g in range(shard * SHARD, (shard + 1) * SHARD):
        own, foe, side = pairing(seed, g)
        if g % 2:
            own, foe = foe, own
        sim = sim_seed(seed, rnd, g)
        rng = np.random.default_rng([8117, seed, rnd, g])
        peer = bool(rng.random() < PEER)
        _, prior = public_info(own, foe, seed)
        if peer not in matches:
            matches[peer] = peer_match(seed, rnd) if peer else Match()
        match = matches[peer]
        match.reset(own, foe, sim, side, preview="native")
        if peer:
            match.opponent.generator.manual_seed(sim + 1_000_000_000)
        torch.manual_seed(sim + 700_000_000)
        start = len(labels)
        positions = []
        done = False
        while not done:
            raw = match.obs()
            obs, view = batch_obs(raw), match.view
            pos = projection(view)
            if valid(pos):
                positions.append(features(pos))
            out = plan(model, obs, view, seed, prior, beta)
            if out["ids"] is not None:
                frame = options(model.base, raw, view, seed)
                # Candidate ids index the planner's pair list; the student's must be identical.
                assert torch.equal(frame[1], out["pairs"])
                labels.append(
                    dict(
                        raw=raw,
                        pairs=frame[1],
                        bias=frame[2],
                        ids=torch.tensor(out["ids"]),
                        target=soft_target(out["values"], out["gap"], TAU),
                        values=torch.tensor(out["values"], dtype=torch.float32),
                        game=g,
                        round=rnd,
                    )
                )
            choice = out["action"]
            if rng.random() < EXPLORE:
                pairs, scores = prior_scores(model, obs, view, seed)
                p = np.exp(scores - scores.max())
                choice = pairs[int(rng.choice(len(p), p=p / p.sum()))].tolist()
            done, r = match.step(choice)
        vx.extend(positions)
        vy.extend([(r + 1) / 2] * len(positions))
        vg.extend([g] * len(positions))
        games.append(
            dict(
                seed=seed,
                round=rnd,
                game=g,
                own=Path(own).stem,
                foe=Path(foe).stem,
                sim=sim,
                side=side,
                opponent=f"peer-{peer_seed(seed)}" if peer else "released-bc",
                reward=r,
                turns=match.battle.turn,
                labelled=len(labels) - start,
            )
        )
    save(
        dest,
        dict(
            labels=labels,
            value_x=np.asarray(vx, dtype=np.float32),
            value_y=np.asarray(vy, dtype=np.float32),
            value_game=np.asarray(vg),
            games=games,
        ),
    )


def load_data(seed, rounds):
    labels, vx, vy, vgroup, games = [], [], [], [], []
    for rnd in rounds:
        files = sorted((round_dir(rnd) / "data" / f"seed-{seed}").glob("*.pt"))
        assert len(files) == GAMES // SHARD, (seed, rnd, len(files))
        for f in files:
            d = torch.load(f, map_location="cpu", weights_only=False)
            labels.extend(d["labels"])
            vx.append(d["value_x"])
            vy.append(d["value_y"])
            vgroup.extend((rnd, int(g)) for g in d["value_game"])
            games.extend(d["games"])
    return labels, np.concatenate(vx), np.concatenate(vy), vgroup, games


def student_logp(model, rows):
    dist, _, _ = joint(model, [(r["raw"], r["pairs"], r["bias"]) for r in rows], 1.0)
    return dist.logits


def train_policy(seed, rnd, labels):
    anchor = policy(seed, rnd)
    student = copy.deepcopy(anchor).eval().requires_grad_(True)
    opt = torch.optim.Adam(student.parameters(), lr=LR, eps=1e-5)
    gen = torch.Generator().manual_seed(9311 + 17 * seed + rnd)
    torch.manual_seed(5527 + 17 * seed + rnd)
    hold = [i for i, r in enumerate(labels) if in_holdout(r["round"], r["game"], POLICY_HOLDOUT)]
    held = set(hold)
    fit = [i for i in range(len(labels)) if i not in held]
    assert hold and fit

    def batch_loss(ix, model):
        rows = [labels[i] for i in ix]
        logp = student_logp(model, rows)
        with torch.no_grad():
            anchor_logp = student_logp(anchor, rows)
        cand, target = pad_candidates(
            [r["ids"] for r in rows], [r["target"] for r in rows], CONFIGS[MODE][0]
        )
        loss, ce, kl = distill_loss(logp, cand, target, anchor_logp, KL_WEIGHT)
        best = cand.gather(1, target.argmax(1, keepdim=True))[:, 0]
        agree = (logp.argmax(1) == best).float().mean()
        return loss, ce, kl, agree

    def held_metrics(model):
        totals = np.zeros(4)
        with torch.no_grad():
            for ix in torch.tensor(hold).split(256):
                parts = batch_loss(ix.tolist(), model)
                totals += len(ix) * np.array([float(x) for x in parts])
        return dict(zip(("loss", "ce", "kl", "agreement"), totals / len(hold), strict=True))

    logs = [dict(seed=seed, round=rnd + 1, epoch=0, **held_metrics(student))]
    best = (logs[0]["ce"], 0, copy.deepcopy(student.state_dict()))
    for epoch in range(1, EPOCHS + 1):
        order = torch.tensor(fit)[torch.randperm(len(fit), generator=gen)]
        for ix in order.split(BATCH):
            loss = batch_loss(ix.tolist(), student)[0]
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(student.parameters(), 0.5, error_if_nonfinite=True)
            opt.step()
        logs.append(dict(seed=seed, round=rnd + 1, epoch=epoch, **held_metrics(student)))
        print(seed, logs[-1], flush=True)
        if logs[-1]["ce"] < best[0]:
            best = (logs[-1]["ce"], epoch, copy.deepcopy(student.state_dict()))
    # Round 1 kept the last epoch; from round 2 on (--best-epoch) keep the epoch with
    # the lowest held-out cross-entropy to the planner (epoch 0 = previous policy).
    kept = best[1] if BEST_EPOCH else EPOCHS
    state = best[2] if BEST_EPOCH else student.state_dict()
    for row in logs:
        row["kept"] = row["epoch"] == kept
    print(seed, "keeping epoch", kept, flush=True)
    dest = round_dir(rnd + 1) / f"policy-{seed}.pt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    save(dest, dict(seed=seed, round=rnd + 1, model=state, labels=len(labels), epoch=kept))
    atomic_rows(OUT / "training" / f"policy-round-{rnd + 1}-{seed}.csv", logs)


def fit_value(seed, rnd, x, y, groups):
    test = np.array([in_holdout(r, g, VALUE_HOLDOUT, "value") for r, g in groups])
    gid = np.array([r * 1_000_000 + g for r, g in groups])
    _, inverse, counts = np.unique(gid, return_inverse=True, return_counts=True)
    w = 1 / counts[inverse]  # each game counts once, however many positions it has
    old = leaf_value(seed, rnd)
    new = regress(x[~test], y[~test], w[~test])

    def prob(beta):
        return 1 / (1 + np.exp(-np.clip(x[test] @ beta, -25, 25)))

    old_brier = weighted_brier(prob(old), y[test], gid[test])
    new_brier = weighted_brier(prob(new), y[test], gid[test])
    adopt = new_brier < old_brier
    beta = regress(x, y, w) if adopt else old
    dest = round_dir(rnd + 1) / f"value-{seed}.npy"
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.save(dest, beta)
    row = dict(
        seed=seed,
        round=rnd + 1,
        positions=len(y),
        games=len(set(gid)),
        heldout_games=len(set(gid[test])),
        previous_brier=old_brier,
        refit_brier=new_brier,
        adopted=adopt,
    )
    atomic_rows(OUT / "training" / f"value-round-{rnd + 1}-{seed}.csv", [row])
    print(row, flush=True)


def train(rnd):
    for seed in SEEDS:
        labels, x, y, groups, games = load_data(seed, range(rnd + 1))
        atomic_rows(OUT / "training" / f"games-round-{rnd}-{seed}.csv", games)
        train_policy(seed, rnd, labels)
        fit_value(seed, rnd, x, y, groups)


def transfer_rival(match):
    """Make `match.opponent` play the independent PPO (as `mb_opponent_search.score`)."""
    from mb_policy_transfer import opponent
    from poke_env.environment import DoublesEnv

    match.opponent = copy.copy(match.opponent)
    match.opponent.generator = torch.Generator()
    other = opponent()

    def rival(view):
        raw = match.player.embed_battle(view, fake_rating=2000)
        mask = np.asarray(DoublesEnv.get_action_mask(view), dtype=np.int8)
        chosen = match.opponent.sample(other, batch_obs(dict(observation=raw, action_mask=mask)))[
            0
        ][0]
        return DoublesEnv.action_to_order(chosen.numpy(), view, strict=True).message.removeprefix(
            "/choose "
        )

    match.opponent.order = rival


@torch.no_grad()
def play_games(seed, rnd, kind, cell, games, transfer=False):
    """Play `games` seat-alternating games of one matchup with the round-`rnd` planner/student."""
    i, j, d, own, foe, start = cell
    public, prior = public_info(own, foe, seed)
    lineup = optimize(own, public, seed)
    model, beta = policy(seed, rnd), leaf_value(seed, rnd)
    match = Match()
    if transfer:
        transfer_rival(match)

    def pick(view):
        assert public_sets(view) == public
        return lineup["selected"]

    rows = []
    for k in range(games):
        sim, side = start + k, ("p1", "p2")[k % 2]
        match.reset(own, foe, sim, side, preview_picker=pick)
        torch.manual_seed(sim + 700_000_000)
        done = False
        while not done:
            obs = batch_obs(match.obs())
            if kind == "planner":
                choice = plan(model, obs, match.view, seed, prior, beta)["action"]
            else:
                pairs, scores = prior_scores(model, obs, match.view, seed)
                choice = pairs[int(scores.argmax())].tolist()
            done, r = match.step(choice)
        rows.append(
            dict(
                method=f"ei-{kind}-round-{rnd}",
                training_seed=seed,
                i=i,
                j=j,
                direction=d,
                k=k,
                own=Path(own).stem,
                foe=Path(foe).stem,
                sim=sim,
                side=side,
                lineup=match.lineup,
                opp_lineup=match.opponent.lineup,
                reward=r,
                turns=match.battle.turn,
            )
        )
        if transfer:
            rows[-1]["opponent"] = "shared-2-262144-normal"
    return rows


def dev_score(task):
    seed, rnd, kind, cell = task
    return play_games(seed, rnd, kind, cell, EVAL_GAMES)


def evaluate(rnd, kind, jobs):
    cells = list(schedule("validation"))
    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        for seed in SEEDS:
            dest = OUT / "scores" / f"development-{kind}-round-{rnd}-{seed}.csv"
            if dest.exists():
                continue
            rows = [
                r
                for part in pool.map(dev_score, [(seed, rnd, kind, c) for c in cells])
                for r in part
            ]
            assert len(rows) == EVAL_GAMES * len(cells)
            if rnd == 0 and kind == "planner":
                # Round 0 is the frozen reply-deep planner. On Sketch5 it replays the stored
                # games exactly; on other CPUs (e.g. Apple ARM) float differences change
                # sampled moves, so only report agreement unless --strict-replay is set.
                with (SEARCH / "scores" / f"validation-{MODE}-{seed}.csv").open() as f:
                    old = list(csv.DictReader(f))
                new_key = [(r["sim"], r["side"], int(r["reward"])) for r in rows]
                old_key = [(int(o["sim"]), o["side"], int(o["reward"])) for o in old]
                assert [k[:2] for k in new_key] == [k[:2] for k in old_key], "schedule differs"
                same = sum(a == b for a, b in zip(new_key, old_key, strict=True))
                print(
                    f"replay seed {seed}: {same}/{len(rows)} outcomes match the stored run; "
                    f"wins {sum(k[2] == 1 for k in new_key)} here vs "
                    f"{sum(k[2] == 1 for k in old_key)} stored",
                    flush=True,
                )
                assert not STRICT_REPLAY or same == len(rows), (
                    f"round-0 planner did not reproduce reply-deep for seed {seed}"
                )
            atomic_rows(dest, rows)
            print(kind, rnd, seed, sum(r["reward"] == 1 for r in rows), len(rows), flush=True)


def summarize():
    rows = []
    for f in sorted((OUT / "scores").glob("development-*.csv")):
        with f.open() as h:
            games = list(csv.DictReader(h))
        rows.append(
            dict(
                file=f.name,
                method=games[0]["method"],
                seed=games[0]["training_seed"],
                wins=sum(g["reward"] == "1" for g in games),
                games=len(games),
            )
        )
    by = {}
    for r in rows:
        w, n = by.get(r["method"], (0, 0))
        by[r["method"]] = (w + r["wins"], n + r["games"])
    table = [dict(method=m, wins=w, games=n, win_rate=w / n) for m, (w, n) in sorted(by.items())]
    atomic_rows(OUT / "development-summary.csv", table)
    for t in table:
        print(t)


def check():
    """Smoke test on one training game: planner equivalence, collection and one update."""
    seed = SEEDS[0]
    own, foe, side = pairing(seed, 0)
    _, prior = public_info(own, foe, seed)
    model = policy(seed, 0)
    match = Match()
    match.reset(own, foe, sim_seed(seed, 0, 0), side, preview="native")
    compared = 0
    done = False
    while not done and compared < 6:
        obs = batch_obs(match.obs())
        out = plan(model, obs, match.view, seed, prior, leaf_value(seed, 0))
        ref = act(model, obs, match.view, seed, prior, MODE)[0]
        assert out["action"] == ref, (out["action"], ref)
        if out["ids"] is not None:
            # The distribution the student is trained on is the planner's own prior.
            raw = match.obs()
            frame = options(model.base, raw, match.view, seed)
            assert torch.equal(frame[1], out["pairs"])
            _, scores = prior_scores(model, obs, match.view, seed)
            torch.testing.assert_close(
                student_logp(model, [dict(raw=raw, pairs=frame[1], bias=frame[2])])[0],
                torch.as_tensor(scores, dtype=torch.float32).log_softmax(0),
                atol=1e-4,
                rtol=1e-4,
            )
            compared += 1
        done, _ = match.step(out["action"])
    assert compared, "no searched decision in the check game"
    print("plan() matches reply-deep on", compared, "searched decisions", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("check", "collect", "train", "evaluate", "summarize"))
    p.add_argument("--round", type=int, default=0)
    p.add_argument("--kind", choices=("planner", "student"), default="planner")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument(
        "--strict-replay",
        action="store_true",
        help="require round 0 to replay the stored Sketch5 games exactly",
    )
    p.add_argument(
        "--best-epoch",
        action="store_true",
        help="keep the policy epoch with the lowest held-out cross-entropy, not the last",
    )
    args = p.parse_args()
    STRICT_REPLAY = args.strict_replay
    BEST_EPOCH = args.best_epoch
    verify()
    assert_disjoint(SPEC["own_train"] + SPEC["foe_train"], reserved_rosters())
    if args.stage == "check":
        check()
    elif args.stage == "collect":
        tasks = [(s, args.round, k) for k in range(GAMES // SHARD) for s in SEEDS]
        with ProcessPoolExecutor(
            args.jobs, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            for i, _ in enumerate(pool.map(collect, tasks)):
                if (i + 1) % 16 == 0:
                    print("collected shards", i + 1, "of", len(tasks), flush=True)
    elif args.stage == "train":
        train(args.round)
    elif args.stage == "evaluate":
        evaluate(args.round, args.kind, args.jobs)
    else:
        summarize()
