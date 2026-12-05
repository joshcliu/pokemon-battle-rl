"""Rebuild public joint-action features and episode boundaries from archived search rollouts."""
import argparse
import gzip
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import mb_benchmark_league as league
import mb_grounded_joint as grounded
import mb_joint_mechanics_ppo as mechanics
import mb_pair_policy as parent
import train_mb_search_policy_ppo as logged

NAME = "sketch5-mb-joint-iql"
RUN = league.ROOT / "runs" / NAME
OUT = league.ROOT / "results" / NAME
WIDTH = 8
SEEDS = tuple(league.SEEDS)


def read(path):
    return json.loads(path.read_text())


def frozen(seed):
    return logged.ei.policy(seed, 2)


def actor_tokens(raw):
    mons = raw.reshape(len(raw), 12, -1)
    slots = mons[:, :, -9:-7].transpose(1, 2)
    sides = []
    for offset in (0, 6):
        flags = slots[:, :, offset:offset+6]
        assert (flags.sum(2) <= 1).all()
        sides.append(torch.where(flags.amax(2) > 0, flags.argmax(2) + offset + 1, 13))
    return torch.cat(sides, dim=1)


@torch.no_grad()
def encode(seed, raw_frames, short, values, means, taken):
    frames = [logged.base.decode(x) for x in raw_frames]
    encoder = frozen(seed).base.pi_features_extractor
    encoded = []
    with encoder.pokemon_encoder.register_forward_hook(lambda _m, _x, y: encoded.append(y)):
        prior, _, _ = mechanics.joint(frozen(seed), [f[:3] for f in frames], 1.)
    assert len(encoded) == 1
    slots = actor_tokens(torch.stack([torch.from_numpy(f[0]["observation"]) for f in frames]))
    n = len(frames)
    pairs = torch.zeros(n, WIDTH, 2, dtype=torch.long)
    names = torch.zeros_like(pairs)
    summary = torch.zeros(n, WIDTH, 3)
    base = torch.zeros(n, WIDTH)
    valid = torch.zeros(n, WIDTH, dtype=torch.bool)
    chosen = []
    searchable = []
    for t, ((_, actions, _, semantic), ids, q, mean, a) in enumerate(zip(frames, short, values, means, taken, strict=True)):
        searched = bool(np.isfinite(mean))
        if searched:
            assert 1 < len(ids) <= WIDTH
            indices, forecast, best, selected = np.asarray(ids), np.asarray(q), (mean+1)/2, a
        else:
            indices, forecast, best, selected = np.asarray([ids[a]]), np.zeros(1), .5, 0
        k = len(indices)
        prior_logp = prior.logits[t, indices]
        logits = (prior_logp + 40 * torch.as_tensor(forecast, dtype=torch.float32))/logged.TEMPERATURE
        pairs[t, :k] = actions[indices]
        names[t, :k] = torch.from_numpy(semantic[np.arange(2)[None, :], pairs[t, :k].numpy()].copy()).long()
        base[t, :k] = logits - logits.max()
        summary[t, :k, 0] = torch.as_tensor(best+forecast)
        summary[t, :k, 1] = prior_logp.clamp(-20, 0)/10
        summary[t, :k, 2] = float(searched)
        valid[t, :k] = True
        chosen.append(int(selected))
        searchable.append(searched)
    return dict(tokens=encoded[0].half(), slots=slots.byte(), pairs=pairs.byte(), names=names.short(),
                features=summary, base=base, valid=valid, chosen=torch.tensor(chosen), search=torch.tensor(searchable))


def split():
    teams = np.random.default_rng(20267920).permutation(sorted(logged.rosters()))
    assert len(teams) == 418
    return {Path(t).stem: int(i < 64) for i, t in enumerate(teams)}


def cache(seed):
    dest = RUN/f"cache-{seed}.pt"
    meta = OUT/f"data-{seed}.json"
    if dest.exists() and meta.exists():
        return
    groups = split()
    counter = Counter()
    episodes, chunks, sources = [], [], {}
    cursor = 0
    for u in range(8):
        for k in range(logged.SHARDS):
            path = logged.shard(seed, u, k)
            sources[str(path.relative_to(league.ROOT))] = league.v1.filehash(path)
            with gzip.open(path, "rb") as stream:
                rollout = pickle.load(stream)
            length = len(rollout["fs"])
            assert length == logged.HORIZON
            selection, info = [], []
            for j, ep in enumerate(rollout["episodes"]):
                start = ep["start"]
                stop = rollout["episodes"][j+1]["start"] if j+1 < len(rollout["episodes"]) else length
                val = groups[ep["own"]]
                if val != groups[ep["foe"]]:
                    counter["excluded_mixed_games"] += 1
                    continue
                complete = "terminal" in ep
                assert complete or stop == length
                for t in range(start, stop):
                    terminal = complete and t+1 == stop
                    nxt = cursor+len(selection)+1 if t+1 < stop else -1
                    info.append([val, int(terminal), ep["terminal"] if terminal else 0., nxt,
                                 league.OPPONENTS.index(ep["op"])])
                    selection.append(t)
                episodes.append({**ep, "length":stop-start, "validation":bool(val), "update":u, "shard":k})
                counter["validation_games" if val else "training_games"] += 1
                counter["cutoffs" if not complete else "finished"] += 1
            if not selection:
                continue
            f, c, q, m, a = ([rollout[key][i] for i in selection] for key in ("fs", "choices", "q", "means", "a"))
            chunk = encode(seed, f, c, q, m, a)
            for idx, key in enumerate(("validation", "terminal", "reward", "next", "op")):
                chunk[key] = torch.tensor([row[idx] for row in info], dtype=torch.float32 if key=="reward" else torch.long)
            chunks.append(chunk)
            cursor += len(selection)
    bank = {key:torch.cat([c[key] for c in chunks]) for key in chunks[0]}
    eligible = (bank["next"] >= 0) | bank["terminal"].bool()
    live = bank["next"] >= 0
    assert (bank["next"][live] == torch.arange(cursor)[live]+1).all()
    assert (bank["validation"][live] == bank["validation"][bank["next"][live]]).all()
    assert (bank["reward"][~bank["terminal"].bool()] == 0).all()
    assert torch.isfinite(bank["features"]).all() and torch.isfinite(bank["tokens"]).all()
    counts = {}
    for label, flag in (("fitting",0),("validation",1)):
        in_split = bank["validation"] == flag
        ended = in_split & bank["terminal"].bool()
        counts[label] = dict(observed=int(in_split.sum()), td_decisions=int((in_split & eligible).sum()),
             actor_decisions=int((in_split & bank["search"]).sum()),
             terminal_rewards=dict(Counter(map(str, bank["reward"][ended].int().tolist()))))
    grounded.atomic(dest, bank)
    league.v1.save(meta,dict(seed=seed,summary=dict(counter),counts=counts,episodes=episodes,sources=sources))
    print(seed, dict(counter), counts, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("seed", type=int, choices=SEEDS)
    args = ap.parse_args()
    logged.base.init()
    cache(args.seed)

