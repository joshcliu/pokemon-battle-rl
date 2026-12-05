"""Check the effect of arbitrary public roster indices on the opponent's joint action forecast."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_wide_partner_data as wide
import train_mb_contextual_replies as response
from vgc_posttrain import players

data, league = wide.data, wide.league
NAME = "sketch5-mb-roster-order-forecast"
RUN, OUT = data.ROOT / "runs" / NAME, data.ROOT / "results" / NAME
PUBLIC = data.context.ei.public_beliefs


def ensemble(get, raw):
    observation = raw["observation"]
    n = len(observation)
    pokemon = observation.reshape(n, 12, -1)
    slots = torch.arange(6)
    eye = torch.eye(6, dtype=pokemon.dtype)
    examples, rotations = [], []
    for offset in range(6):
        our_order, their_order = slots.roll(-offset), slots.roll(offset)
        order = torch.cat((our_order, 6 + their_order))
        obs = pokemon[:, order].clone()
        obs[:, :, -7:-1] = eye.repeat(2, 1)
        examples.append(obs.flatten(1))
        rotations.append(our_order)
    torch.testing.assert_close(observation, examples[0], rtol=0, atol=0)
    variants = dict(observation=torch.cat(examples), action_mask=raw["action_mask"].repeat(6, 1))
    logits, values = get(variants, actor_grad=False)
    logits = logits.reshape(6, n, 2, 107)
    aligned = logits.clone()
    for k, order in enumerate(rotations):
        aligned[k, :, :, 1:7] = logits[k, :, :, 1:7].index_select(-1, order.argsort())
    return aligned.mean(0).reshape(n, -1), values[:n]


def encodings(view, pos, prior, count, capture=None):
    policy = players()[0].policy
    get = policy.get_logits
    def forward(raw, actor_grad):
        assert not actor_grad
        alt = ensemble(get, raw)
        if capture is None:
            return alt
        base = get(raw, actor_grad=False)
        capture(base[0].reshape(count, 2, 107), alt[0].reshape(count, 2, 107))
        return base
    with patch.object(policy, "get_logits", forward):
        return PUBLIC(view, pos, prior, count)


def measure(row, base, alt):
    ids = torch.from_numpy(row["ids"]).long()
    mask = ids >= 0
    logits = torch.stack((base.gather(2, ids.clamp_min(0)), alt.gather(2, ids.clamp_min(0))))
    archived = torch.from_numpy(row["prior"])[mask]
    torch.testing.assert_close(logits[0][mask].half(), archived, rtol=0, atol=0)
    prob = response.dense_probs(logits, ids[None].expand(2, -1, -1, -1)).reshape(2, -1)
    target = row["target"]
    code = 47 * target[0] + target[1] if min(target) >= 0 else -1
    ok = code >= 0 and bool(prob[0, code] > 0)
    assert not ok or prob[1, code] > 0
    top = prob.argmax(1)
    return dict(request=row["request"], target=target, supported=ok,
                loss=(-prob[:, code].clamp_min(1.e-20).log()).tolist() if ok else [0., 0.],
                correct=(top == code).int().tolist(), modal_change=int(top[0] != top[1]),
                tv=float((prob[1] - prob[0]).abs().sum() / 2))


def dest(r, rep):
    return RUN / "games" / f"{r['index']}-{rep}.json"


@torch.no_grad()
def replay(task):
    r, rep = task
    file = dest(r, rep)
    if file.exists():
        return
    archive = data.load_gzip(data.filename(r, rep))
    m = data.Match()
    s, own, foe = r["seed"], r["own"], r["foe"]
    league.league_opponent(m, r["op"], own, foe)
    act = data.context.policy(s, own, foe, "heuristic")
    m.reset(own, foe, archive["sim"], r["seat"], preview="native")
    torch.manual_seed(archive["sim"] + 700000000)
    eligible = {x["request"]: x for x in archive["rows"]}
    rows = []
    for request in range(600):
        row = eligible.get(request)
        if row is None:
            action = act(m, m.view, data.batch_obs(m.obs()))
        else:
            def record(original, alternate):
                rows.append(measure(row, original, alternate))
            with patch.object(data.context.ei, "public_beliefs", lambda *args: encodings(*args, capture=record)):
                action = act(m, m.view, data.batch_obs(m.obs()))
            assert action == row["actor"] and m.battle.turn == row["turn"]
        done, reward = m.step(action)
        if done:
            break
    assert done and reward == archive["reward"] and len(rows) == len(eligible)
    assert (m.lineup, m.opponent.lineup, m.battle.turn) == (archive["lineup"], archive["opponent_lineup"], archive["turns"])
    league.write_locked(file, dict(**r, rep=rep, sim=archive["sim"], lineup=m.lineup, opp_lineup=m.opponent.lineup, rows=rows))


def summarize(games):
    weights = data.read(league.OUT / "weights.json")["weights"]
    rng = np.random.default_rng(6530041)
    point, boot = np.zeros(4), np.zeros((20000, 4))
    results, matrix = {}, []
    for op, w in weights.items():
        group = [g for g in games if g["op"] == op]
        pairs = []
        for idx in sorted({g["index"] for g in group}):
            rows = [r for g in group if g["index"] == idx for r in g["rows"]]
            sums = np.array([r["loss"] + r["correct"] + [int(r["supported"]), 1] for r in rows]).sum(0)
            pairs.append(sums)
        p = np.array(pairs)
        def metrics(t):
            return t[..., :4] / t[..., [4, 4, 5, 5]]
        means = metrics(p.sum(0))
        point += w * means
        boot += w * metrics(p[rng.integers(len(p), size=(len(boot), len(p)))].sum(1))
        results[op] = means.tolist()
        matrix.extend({k: v for k, v in g.items() if k != "rows"} for g in group)
    rows = [r for g in games for r in g["rows"]]
    ci = np.quantile(boot[:, [1, 3]] - boot[:, [0, 2]], [.025, .975], axis=0).T
    ref = data.read(data.OUT / "prediction-2.json")["comparison"]["original"]
    np.testing.assert_allclose(point[[0, 2]], [ref["weighted_nll"], ref["weighted_top1"]], atol=.001)
    value = dict(metrics=point.tolist(), intervals=ci.tolist(), by_opponent=results, positions=len(rows),
                 supported=sum(r["supported"] for r in rows), changed=sum(r["modal_change"] for r in rows),
                 mean_tv=float(np.mean([r["tv"] for r in rows])), passed=bool(point[1]<point[0] and point[3]>=point[2]))
    league.write_locked(OUT / "forecast.json", value)
    league.write_locked(OUT / "team-matrix.json", matrix)
    text = ["# Roster positions in the public opponent forecast", "",
            f"On {len(rows):,} decisions from 128 replayed games, rotating the six roster indices changed the most probable joint reply on {value['changed']} decisions. The same original public observation, legal options and opponent command were used for both predictors.", "",
            "| Public opponent encoding | Supported negative log likelihood ↓ | Exact joint order, all decisions |",
            "|---|---:|---:|", f"| Alphabetical | {point[0]:.3f} | {point[2]:.2%} |",
            f"| Mean logits over six roster orders | {point[1]:.3f} | {point[3]:.2%} |", "",
            f"The paired likelihood change was {point[1]-point[0]:+.3f} [{ci[0,0]:+.3f}, {ci[0,1]:+.3f}]. The exact-order change was {100*(point[3]-point[2]):+.2f} points [{100*ci[1,0]:+.2f}, {100*ci[1,1]:+.2f}].",
            "", "The encoding " + ("passed" if value["passed"] else "missed") + " the prespecified forecast gate.",
            "", "[Protocol](protocol.md) · [Exact team pairs and native fours](team-matrix.json) · [Metrics by opponent](forecast.json)"]
    (OUT / "README.md").write_text("\n".join(text) + "\n")
    print(value, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=16)
    a = p.parse_args()
    data.init()
    fixtures = [r for r in data.fixture_bank() if r["validation"]]
    refs = [Path(__file__), OUT / "protocol.md", data.OUT / "data.json", Path(response.__file__)]
    league.write_locked(OUT / "inputs-v2.json", dict(fixtures=fixtures, hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs}))
    tasks = [(r, rep) for r in fixtures for rep in range(2)]
    wide.exp.pool(replay, [t for t in tasks if not dest(*t).exists()], a.jobs)
    summarize([data.read(dest(*t)) for t in tasks])

