"""Compare cheap joint-command targets with played-out search-policy returns on training teams."""
import argparse
import functools
import gzip
import hashlib
import multiprocessing
import pickle
import struct
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from pokemon_rl import battle as battle_module

import mb_benchmark_league as league
import mb_context_credit_data as data
import mb_expert_iteration as expert
from train_mb_pair_ppo import init
from vgc_posttrain import Match, batch_obs

NAME = "sketch5-mb-continuation-credit"
OUT = league.ROOT / "results" / NAME
RUN = league.ROOT / "runs" / NAME
DRAWS = 6
LIMITS = dict(zip(league.OPPONENTS, [4, 4, 4, 14, 14]))


def read(i):
    with gzip.open(data.path(i), "rb") as stream:
        return pickle.load(stream)


def cases():
    counts = dict.fromkeys(LIMITS, 0)
    selected = []
    for i in range(data.GAMES):
        g = read(i)
        op = g["op"]
        if counts[op] == LIMITS[op]:
            continue
        for j, root in enumerate(g["rows"]):
            if root["turn"] < 2 or len(root["actions"]) != 4 or not np.isfinite(root["outcomes"][:, :, 0]).all():
                continue
            counts[op] += 1
            selected.append((i, j))
            break
        if counts == LIMITS:
            return selected
    raise ValueError(f"Incomplete bank {counts}")


def write_bridge():
    # Derive a training-only transport from the pinned bridge. The benchmark keeps the original.
    source = (league.ROOT / "simulator/bridge.cjs").read_text()
    marker = "function handle(command) {"
    assert source.count(marker) == 1
    addition = 'if (command.op === "reseed") { battle.resetRNG(command.seed); return {}; }'
    bridge = RUN / "simulator/bridge.cjs"
    bridge.parent.mkdir(parents=True, exist_ok=True)
    bridge.write_text(source.replace(marker, marker + "\n  " + addition))
    return bridge


@functools.lru_cache(maxsize=1)
def branch_match():
    node = battle_module.node_binary()
    with patch.object(battle_module, "ROOT", RUN), patch.object(battle_module, "node_binary", lambda: node):
        return Match(independent=True)


@torch.no_grad()
def measure(spec):
    index, j = spec
    dest = RUN / "branches" / f"{index}-{j}.json"
    if dest.exists():
        return
    game = read(index)
    root = game["rows"][j]
    own, foe, seat, op, seed, sim, _ = data.fixture(index)
    play = league.battle_policy("heuristic", seed, own, foe, "candidate")
    match = branch_match()
    # A cached Match must get the default opponent before installing the current fixture.
    from vgc_posttrain import players
    match.opponent = players()[1]
    league.league_opponent(match, op, own, foe)
    setup = (own, foe, sim, seat)
    match.reset(*setup, preview="native")
    actor_rng = torch.Generator().manual_seed(sim + 1020)
    model = expert.policy(seed, 2)
    for _ in range(root["request"]):
        pairs, scores = expert.prior_scores(model, batch_obs(match.obs()), match.view, seed)
        chosen = torch.multinomial(torch.from_numpy(scores / 1.5).softmax(0), 1, generator=actor_rng)
        done, _ = match.step(pairs[int(chosen)].tolist())
        assert not done
    assert match.battle.turn == root["turn"]
    np.testing.assert_array_equal(match.obs()["observation"], root["obs"])
    prefix = match.battle.input_log[2:].copy()
    draws = []
    for draw in range(DRAWS):
        branch_seed = hashlib.sha256(f"deployed-credit-{sim}-{root['request']}-{draw}".encode()).digest()
        values = []
        for action in root["actions"]:
            match.reset(*setup, preview="native")
            assert (match.lineup, match.opponent.lineup) == (game["lineup"], game["opp_lineup"])
            for step in prefix:
                assert step["op"] == "step"
                match.battle.step(step["choices"])
            np.testing.assert_array_equal(match.obs()["observation"], root["obs"])
            match.battle._call(dict(op="reseed", seed=list(struct.unpack("<4H", branch_seed[:8]))))
            match.opponent.generator.manual_seed(sim + 2250031 + draw * 153321)
            done, reward = match.step(action.tolist())
            while not done:
                chosen = play(match, match.view, batch_obs(match.obs()))
                done, reward = match.step(chosen)
            values.append((1 + reward) / 2)
        draws.append(values)
    league.v1.save(dest, dict(index=index, request=root["request"], turn=root["turn"], seed=seed,
        own=game["own"], foe=game["foe"], seat=seat, opponent=op, sim=sim,
        lineups=[game["lineup"], game["opp_lineup"]], orders=root["orders"],
        cheap=((root["outcomes"][:, :, 0]+1)/2).tolist(), deployed=draws))


def report(selected):
    import json
    rows = [json.loads((RUN / "branches" / f"{i}-{j}.json").read_text()) for i, j in selected]
    weights = json.loads((league.OUT / "weights.json").read_text())["weights"]
    groups = {op: np.array([i for i, row in enumerate(rows) if row["opponent"] == op]) for op in LIMITS}
    cheap = np.array([row["cheap"] for row in rows]).mean(axis=1)
    deployed = np.array([row["deployed"] for row in rows])
    a, b = deployed[:, :3].mean(1), deployed[:, 3:].mean(1)
    all_draws = (a + b) / 2
    i = np.arange(len(rows))
    cheap_selected = cheap.argmax(1)
    cheap_effect = all_draws[i, cheap_selected] - all_draws[:, 0]
    authentic_effect = (b[i, a.argmax(1)] + a[i, b.argmax(1)]) / 2 - all_draws[:, 0]
    rng = np.random.default_rng(792062)
    samples = {op:rng.choice(ids, size=(10000,len(ids))) for op,ids in groups.items()}
    def effect(values):
        mean = sum(weights[op] * values[ids].mean() for op, ids in groups.items())
        boot = sum(weights[op] * values[ids].mean(1) for op, ids in samples.items())
        return dict(mean=float(mean), paired_95=np.quantile(boot,[.025,.975]).tolist(),
                    by_opponent={op:float(values[ids].mean()) for op,ids in groups.items()})
    xc = cheap - cheap.mean(1,keepdims=True)
    yc = all_draws - all_draws.mean(1,keepdims=True)
    summary = dict(fixtures=len(rows), terminal_games=int(deployed.size), draws=DRAWS,
        cheap_teacher=effect(cheap_effect), authentic_split=effect(authentic_effect),
        cheap_changed=int((cheap_selected != 0).sum()),
        centered_correlation=float(np.corrcoef(xc.ravel(),yc.ravel())[0,1]), records=rows)
    league.v1.save(OUT / "transfer.json",summary)
    print({k:v for k,v in summary.items() if k!="records"},flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    init()
    bridge = write_bridge()
    selected = cases()
    league.write_locked(OUT/"inputs.json", dict(cases=selected, hashes={str(p.relative_to(league.ROOT)):league.v1.filehash(p) for p in
        [OUT/"protocol.md",Path(__file__),data.OUT/"inputs.json",league.OUT/"weights.json",league.ROOT/"simulator/bridge.cjs",bridge]}))
    if args.smoke:
        measure(selected[0])
        return
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=init) as workers:
        for n,_ in enumerate(workers.map(measure,selected),1):
            if n%5==0:print(n,"/",len(selected),flush=True)
    report(selected)


if __name__=="__main__":
    main()

