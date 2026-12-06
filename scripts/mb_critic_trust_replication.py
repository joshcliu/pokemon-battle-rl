"""Replicate the frozen gated critic and fit a replacement rule on paired terminal returns."""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import ablate_mb_neural_chooser_gate as frozen

ev = frozen.ev
critic, data, study, league = ev.critic, ev.data, ev.study, ev.league
NAME = "sketch5-mb-critic-trust-replication"
OUT, RUN = data.ROOT / "results" / NAME, data.ROOT / "runs" / NAME
BASE, LINEAR, HYBRID, TRUST = ev.BASE, ev.LINEAR, frozen.ARM, "paired-return-trust"
ARMS = (BASE, LINEAR, HYBRID, TRUST)
DRAWS = range(200, 204)


def pair(r):
    return tuple(sorted((r["own"], r["foe"])))


def lock():
    if (OUT / "inputs.json").exists():
        return
    template = data.read(ev.parent.OUT / "inputs.json")["matrix"]
    bank = data.read(study.s.OUT / "inputs.json")
    valid, training = sorted(bank["validation_teams"]), sorted(bank["training_teams"])
    hashes = [{league.v1.filehash(data.ROOT / f) for f in files} for files in (valid, training)]
    assert not hashes[0] & hashes[1] and len(hashes[0]) == len(valid) == 58
    prior, used, sims = set(), set(), set()
    for file in sorted(data.ROOT.glob("results/sketch5-mb-*/inputs.json")):
        if file.parent == OUT:
            continue
        doc = data.read(file)
        if not isinstance(doc, dict):
            continue
        for values in doc.values():
            if not isinstance(values, list):
                continue
            for r in values:
                if not isinstance(r, dict) or not {"own", "foe", "sim"}.issubset(r):
                    continue
                if not isinstance(r["sim"], int):
                    continue
                sims.add(r["sim"])
                if r["own"] in valid and r["foe"] in valid:
                    prior.add(pair(r))
                    used.add((r.get("seed"), r.get("op"), pair(r)))
    candidates = set(combinations(valid, 2)) - {pair(r) for r in template}
    rng = np.random.default_rng(9842543)
    matrix, counts = [], Counter()
    for i in range(256):
        directions = template[(i % 128)*2:(i % 128)*2+2]
        key = directions[0]["seed"], directions[0]["op"]
        choices = sorted(p for p in candidates if (*key, p) not in used)
        fresh = [p for p in choices if p not in prior]
        pool = fresh or choices
        load = min(counts[a] + counts[b] for a,b in pool)
        tied = [p for p in pool if sum(counts[x] for x in p) == load]
        chosen = tied[rng.integers(len(tied))]
        candidates.remove(chosen)
        counts.update(chosen)
        own, foe = chosen if rng.integers(2) else chosen[::-1]
        for d, row in enumerate(directions):
            matrix.append(dict(row, index=i, panel=i//128, own=(own,foe)[d], foe=(foe,own)[d],
                               sim=1760500000+43*i+d))
    assert len(counts) == 58 and len({pair(r) for r in matrix}) == 256
    tr = []
    for k in data.SEEDS:
        for op in league.OPPONENTS:
            for j in range(40 if op in league.OLD else 16):
                own, foe = rng.choice(training, 2, replace=False).tolist()
                i = len(tr)
                tr.append(dict(index=30000+i, seed=k, op=op, own=own, foe=foe,
                               sim=1760700000+37*i, seat=("p1","p2")[(j+k)%2]))
    assert len(tr) == len(matrix) == 512
    new_seeds = {r["sim"] for r in tr + matrix}
    assert len(new_seeds) == 1024 and not sims & new_seeds
    sources = [Path(__file__), OUT/"protocol.md", critic.CHECKPOINT, Path(ev.__file__),
               Path(frozen.__file__), Path(critic.__file__), Path(critic.full.__file__),
               ev.parent.OUT/(LINEAR+".json"), ev.OUT/"gate-lock.json", ev.parent.OUT/"inputs.json",
               league.OUT/"weights.json"]
    league.write_locked(OUT/"inputs.json", dict(matrix=matrix, training=tr, hashes=study.h.j.manifest(sources),
                        new_pairs=len({pair(r) for r in matrix}-prior), roster_appearances=dict(counts)))


class Choices:
    def __init__(self, seed, own, foe, audit):
        self.seed = seed
        self.player = study.Player(seed, own, foe, audit)
        self.proposer, self.linear = ev.linear_parameters()
        self.networks = critic.networks(ev.DIRECT)

    @torch.no_grad()
    def rank(self, match, view, raw):
        def route(x):
            return critic.full.proposer_pick(dict(alternate=True, x=x), self.proposer)
        rec, menu = critic.full.search(self.player, self.seed,
                                     match, view, raw, route)
        left = critic.full.chooser_pick(menu, self.linear)
        if not left:
            return menu["actions"][0], menu["actions"][0], None, menu["safe"], False
        inputs = [torch.as_tensor(v, dtype=torch.float32).unsqueeze(0)
                  for v in (rec["proposal"], menu["x"], menu["gap"])]
        prob = torch.cat([model(*inputs).sigmoid() for model in self.networks])
        margins = prob - prob[:, :1]
        neural = margins[0] - margins[1:].std(0)
        right = 1 + int(neural[1:].argmax())
        scores = menu["gap"] + self.linear @ menu["x"].T
        regular = scores[0] - scores[1:].std(0, ddof=1)
        features = [float(neural[right] - neural[left]), float(menu["gap"][right] - menu["gap"][left]),
                    float(regular[right] - regular[left])]
        return menu["actions"][left], menu["actions"][right], features, True, True


def capture_path(i):
    return RUN / "positions" / f"{i}.json"


def capture(row):
    q = Choices(row["seed"], row["own"], row["foe"], {})
    match = data.Match(independent=True)
    try:
        league.league_opponent(match, row["op"], row["own"], row["foe"])
        match.reset(row["own"], row["foe"], row["sim"], row["seat"], preview="native")
        torch.manual_seed(row["sim"] + 700000000)
        first = None
        while True:
            obs = match.obs()
            a, b, x, _, _ = q.rank(match, match.view, data.batch_obs(obs))
            if a != b:
                prefix = match.battle.input_log[2:].copy()
                first = dict(frame=len(prefix), turn=match.battle.turn, prefix=prefix, digest=data.old.digest(obs),
                             actions=[[a,b]], features=x)
                break
            done, _ = match.step(a)
            if done:
                break
        league.write_locked(capture_path(row["index"]), dict(**row, lineup=match.lineup,
                            opp_lineup=match.opponent.lineup, first=first))
    finally:
        match.battle.close()


def ending_path(i, d):
    return RUN / "endings" / f"{i}-{d}.json"


class LinearContinuation:
    def __init__(self, seed, mode, update, own, foe, audit):
        self.policy = ev.policy(seed, ev.PARITY, own, foe, audit)

    def act(self, match, view, raw):
        return self.policy(match, view, raw), None


def ending(job):
    row, draw = job
    first = data.read(capture_path(row["index"]))["first"]
    module = study.p
    with (patch.object(module, "source_board", lambda _: first), patch.object(module, "drawpath", ending_path),
          patch.object(module.pilot.old, "Player", LinearContinuation)):
        module.run_draw((row, draw))


def collect(jobs):
    rows = data.read(OUT/"inputs.json")["training"]
    study.s.old.exp.pool(capture, [r for r in rows if not capture_path(r["index"]).exists()], jobs)
    records = [data.read(capture_path(r["index"])) for r in rows]
    for r,t in zip(rows, records, strict=True):
        assert all(t[k] == v for k,v in r.items())
    useful = [{k:v for k,v in r.items() if k != "first"} for r in records if r["first"] is not None]
    league.write_locked(OUT/"calibration-positions.json", useful)
    print(len(useful), "distinct first replacement disagreements", flush=True)


def labels(jobs):
    rows = data.read(OUT/"calibration-positions.json")
    tasks = [(r,d) for r in rows for d in DRAWS if not ending_path(r["index"],d).exists()]
    order = np.random.default_rng(581237).permutation(len(tasks))
    study.s.old.exp.pool(ending, [tasks[i] for i in order], jobs)


def fit_ridge(x, y, w):
    mean = np.average(x, axis=0, weights=w)
    scale = np.maximum(np.sqrt(np.average((x-mean)**2, axis=0, weights=w)), 0.01)
    z = np.column_stack((np.ones(len(x)), ((x-mean)/scale).clip(-4,4)))
    w = w / w.sum()
    penalty = np.diag([0., 0.25, 0.25, 0.25])
    beta = np.linalg.solve((z.T*w) @ z+penalty, z.T @ (w*y))
    return dict(mean=mean.tolist(), scale=scale.tolist(), beta=beta.tolist())


def fit_models(rows):
    x = np.asarray([r["features"] for r in rows])
    y = np.asarray([r["gain"] for r in rows])
    mixture = data.read(league.OUT/"weights.json")["weights"]
    # Each training episode had the same chance to contribute within its opponent stratum.
    schedule = Counter(r["op"] for r in data.read(OUT/"inputs.json")["training"])
    w = np.asarray([mixture[r["op"]] / schedule[r["op"]] for r in rows])
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault((r["op"],r["seed"]), []).append(i)
    rng = np.random.default_rng(64913509)
    models = []
    for j in range(129):
        ids = np.arange(len(rows)) if not j else np.concatenate([rng.choice(g,len(g)) for g in groups.values()])
        models.append(fit_ridge(x[ids],y[ids],w[ids]))
    return {k:[m[k] for m in models] for k in ("mean","scale","beta")}


def lower_gain(params, x):
    mean, scale, beta = (np.asarray(params[k]) for k in ("mean","scale","beta"))
    z = ((np.asarray(x)-mean)/scale).clip(-4,4)
    pred = beta[:,0] + (beta[:,1:]*z).sum(1)
    return float(pred[0] - pred[1:].std(ddof=1))


def fit():
    rows = []
    for row in data.read(OUT/"calibration-positions.json"):
        i = row["index"]
        board = data.read(capture_path(i))["first"]
        outcomes = []
        for d in DRAWS:
            rec = data.read(ending_path(i,d))
            assert (rec["digest"],rec["index"],rec["draw"],rec["games"]) == (board["digest"],i,d,2)
            a,b = rec["scores"][0]
            assert a in (0.,.5,1.) and b in (0.,.5,1.)
            outcomes.append([a,b])
        rows.append(dict(**row, features=board["features"], frame=board["frame"],
                         outcomes=outcomes, gain=float(np.mean([b-a for a,b in outcomes]))))
    assert rows
    params = fit_models(rows)
    # Leave out every board involving either team being scored.
    for r in rows:
        teams = set(pair(r))
        keep = [v for v in rows if teams.isdisjoint(pair(v))]
        r["held_prediction"] = lower_gain(fit_models(keep), r["features"])
    league.write_locked(OUT/"trust.json", params)
    league.write_locked(OUT/"calibration.json", rows)
    print("accepted in roster-excluded fits", sum(r["held_prediction"]>0.01 for r in rows), "/", len(rows), flush=True)


@lru_cache(maxsize=1)
def trust():
    return data.read(OUT/"trust.json")


def policy(seed, arm, own, foe, audit):
    if arm == BASE:
        return critic.full.policy(seed, ev.BASE, own, foe, audit)
    if arm == LINEAR:
        return ev.policy(seed, ev.PARITY, own, foe, audit)
    if arm == HYBRID:
        return frozen.policy(seed, HYBRID, own, foe, audit)
    assert arm == TRUST
    q = Choices(seed, own, foe, audit)
    params = trust()
    def act(match, view, raw):
        a,b,x,eligible,intervened = q.rank(match,view,raw)
        diff = a != b
        accept = diff and lower_gain(params,x) > 0.01
        for k,v in (("eligible",eligible), ("intervened",intervened), ("offered",diff), ("accepted",accept)):
            key = "trust_" + k
            audit[key] = audit.get(key,0) + int(v)
        return b if accept else a
    return act


def path(r, a):
    return RUN/"games"/a/f"{r['index']}-{r['direction']}.json"


def game(job):
    runner = study.s.old.exp.games
    with patch.object(runner,"RUN",RUN), patch.object(runner,"policy",policy):
        runner.game(job)


def parity(jobs):
    first = data.read(ev.parent.OUT/"inputs.json")["matrix"]
    sample = [next(r for r in first if r["seed"] == seed and r["op"] == op) for seed in data.SEEDS for op in league.OPPONENTS]
    ids = [(dict(r, index=r["index"]+10000),a) for r in sample for a in ARMS[:3]]
    study.s.old.exp.pool(game, [t for t in ids if not path(*t).exists()], min(48,jobs))
    for (r,a) in ids:
        original = ev.path(dict(r,index=r["index"]-10000),a)
        actual, expected = data.read(path(r,a)), data.read(original)
        assert all(actual[k] == expected[k] for k in ("digest","score","lineup","opp_lineup","turns"))
    print(len(ids), "matched transcripts", flush=True)


def games(stage,jobs):
    arms = (TRUST,) if stage == "challenger" else ARMS[:3]
    if stage == "challenger":
        league.write_locked(OUT/"decision-lock.json", study.h.j.manifest([OUT/"trust.json",OUT/"inputs.json",OUT/"calibration.json"]))
    rows = data.read(OUT/"inputs.json")["matrix"]
    tasks = [(r,a) for r in rows for a in arms if not path(r,a).exists()]
    rng = np.random.default_rng(9134672)
    study.s.old.exp.pool(game,[tasks[i] for i in rng.permutation(len(tasks))],jobs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("lock","collect","labels","fit","parity","controls","challenger"))
    ap.add_argument("--jobs",type=int,default=64)
    args = ap.parse_args()
    data.init()
    if args.stage in ("lock","fit"):
        globals()[args.stage]()
    elif args.stage in ("collect","labels","parity"):
        globals()[args.stage](args.jobs)
    else:
        games(args.stage,args.jobs)

