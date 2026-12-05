"""Replay archived battles to compare BC and PPO opponent priors on identical public beliefs."""
import argparse
import functools
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_transformer_reply_data as archive
from vgc_posttrain import players

data = archive.data
league = data.league
NAME = "sketch5-mb-ppo-reply-prior"
OUT = data.ROOT / "results" / NAME
RUN = data.ROOT / "runs" / NAME
PROXY_SEED = 4


def path(row, rep):
    return RUN / "priors" / f"{row['index']:03d}-{rep}.pkl.gz"


@functools.lru_cache(maxsize=1)
def proxy():
    return data.context.ei.policy(PROXY_SEED, 2)


def intercept(view, pos, prior, count, combine):
    policy = players()[0].policy
    original = policy.get_logits
    def both(raw, *args, **kwargs):
        result = original(raw, *args, **kwargs)
        alt = proxy().battle_logits(raw)[0]
        assert alt.shape == result[0].shape and torch.isfinite(alt).all()
        return (combine(result[0], alt, pos["turn"]), *result[1:])
    with patch.object(policy, "get_logits", both):
        return archive.BELIEFS(view, pos, prior, count)


@torch.no_grad()
def collect(task):
    row, rep = task
    dest = path(row, rep)
    if dest.exists():
        return
    game = data.load_gzip(data.filename(row, rep))
    own, foe, sim, seed, op = (game[k] for k in ("own", "foe", "sim", "seed", "op"))
    actor = data.context.policy(seed, own, foe, "heuristic")
    proxy()
    match = data.Match()
    league.league_opponent(match, op, own, foe)
    match.reset(own, foe, sim, game["seat"], preview="native")
    assert (match.lineup, match.opponent.lineup) == (game["lineup"], game["opponent_lineup"])
    torch.manual_seed(sim + 700000000)
    eligible = {r["request"]: r for r in game["rows"]}
    records = []
    for request in range(600):
        r = eligible.get(request)
        if r is None:
            action = actor(match, match.view, data.batch_obs(match.obs()))
        else:
            def record(bc, ppo, turn):
                ids = r["ids"]
                indices = ids.astype(int).clip(min=0)
                def legal(x):
                    return np.take_along_axis(x.reshape(8, 2, 107).numpy(), indices, axis=2).astype(np.float16)
                original = legal(bc)
                np.testing.assert_array_equal(original[ids>=0], r["prior"][ids>=0])
                assert turn == r["turn"]
                records.append(dict(request=request, turn=turn, prior=legal(ppo)))
                return bc
            with patch.object(data.context.ei, "public_beliefs", lambda *a: intercept(*a, record)):
                action = actor(match, match.view, data.batch_obs(match.obs()))
            assert action == r["actor"]
        done, reward = match.step(action)
        if done:
            break
    else:
        raise RuntimeError(f"Unfinished archive reproduction {sim}")
    assert (reward, match.battle.turn, len(records)) == (game["reward"], game["turns"], len(eligible))
    data.save_gzip(dest, dict(index=row["index"], rep=rep, sim=sim, rows=records))


def run(stage, jobs):
    data.init()
    RUN.mkdir(parents=True, exist_ok=True)
    fixtures = data.fixture_bank()
    refs = [Path(__file__), OUT/"protocol.md", Path(archive.__file__), data.OUT/"data.json",
            data.context.ei.round_dir(2)/f"policy-{PROXY_SEED}.pt"]
    league.write_locked(OUT/"inputs.json", dict(fixtures=fixtures, files={
        str(p.relative_to(data.ROOT)): league.v1.filehash(p) for p in refs}))
    games = [(r, j) for r in fixtures for j in range(2)]
    if stage == "smoke":
        collect(games[0])
        print("reproduced", games[0], flush=True)
        return
    pending = [g for g in games if not path(*g).exists()]
    rng = np.random.default_rng(625183)
    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn"), initializer=data.init) as pool:
        futures = [pool.submit(collect, pending[i]) for i in rng.permutation(len(pending))]
        for n, f in enumerate(as_completed(futures), 1):
            f.result()
            if n%64 == 0 or n == len(futures):
                print(n, "/", len(futures), flush=True)
    records = [dict(index=r["index"], rep=j, sha256=league.v1.filehash(path(r,j))) for r,j in games]
    league.write_locked(OUT/"collection.json", dict(games=records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("smoke", "collect"))
    parser.add_argument("--jobs", type=int, default=20)
    args = parser.parse_args()
    run(args.stage, args.jobs)

