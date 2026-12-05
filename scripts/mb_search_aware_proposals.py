"""Assign each two-move PPO shortlist the terminal return of its actual search winner."""
import argparse
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import eval_mb_ppo_alternative_moves as original
import mb_world_risk_ppo as risk

study, data, league = original.study, original.data, original.league
NAME = "sketch5-mb-search-aware-proposals"
RUN, OUT = data.ROOT / "runs" / NAME, data.ROOT / "results" / NAME
SUBSETS = tuple(combinations(range(4), 2))


def fresh_matrix():
    fixtures = data.read(study.OUT / "inputs.json")["matrix"]
    gp = [fixtures, data.read(risk.OUT / "inputs.json")["matrix"], study.base.matrix(),
          data.read(study.base.labels.OUT / "inputs.json")["matrix"], data.fixture_bank(), data.old.pick_fixtures(),
          study.exp.inputs()["matrix"], data.read(study.exp.games.OUT / "inputs.json")["matrix"],
          data.read(study.exp.previous.OUT / "inputs.json")["matrix"],
          data.read(study.base.labels.games.study.OUT / "inputs.json")["matrix"],
          data.read(study.base.labels.games.study.prior.OUT / "inputs.json")["matrix"]]
    used = {tuple(sorted((r["own"], r["foe"]))) for group in gp for r in group}
    teams = sorted({r[k] for r in data.fixture_bank() if r["validation"] for k in ("own", "foe")})
    rng = np.random.default_rng(73105743)
    rows = []
    for i in range(len(fixtures) // 2):
        while True:
            a, b = rng.choice(teams, 2, replace=False).tolist()
            pair = tuple(sorted((a, b)))
            if pair not in used:
                break
        used.add(pair)
        for j, (own, foe) in enumerate(((a, b), (b, a))):
            rows.append(dict(fixtures[2*i+j], own=own, foe=foe, sim=1460870000+47*i+j))
    return rows


def trace_path(row):
    return RUN / "traces" / f"{row['index']}.json"


def terminal_path(row, draw):
    return RUN / "terminal" / f"{row['index']}-{draw}.json"


@torch.no_grad()
def trace(row):
    if trace_path(row).exists():
        return
    match = data.Match(independent=True)
    try:
        league.league_opponent(match, row["op"], row["own"], row["foe"])
        match.reset(row["own"], row["foe"], row["sim"], row["seat"], preview="native")
        board = data.load_gzip(study.rootfile(row))["board"]
        assert (match.lineup, match.opponent.lineup) == (row["lineup"], row["opp_lineup"])
        for frame in board["prefix"]:
            match.battle.step(frame["choices"])
        assert row["digest"] == data.old.digest(match.obs())
        choose = study.base.previous.reply.policy(row["seed"], study.PARENT, row["own"], row["foe"], {})
        result = {}
        def collect(model, raw, view, seed, prior, beta):
            base = data.ORIGINAL_PLANNER(model, raw, view, seed, prior, beta)
            assert base["worlds"] == 8 and base["action"] == row["actions"][0]
            pairs = base["pairs"]
            others = study.proposals(seed, raw, view, base["ids"], pairs)
            assert pairs[others].tolist() == [row["actions"][j] for j in row["outside"]]
            core = list(base["ids"][:6])
            engine = study.ei.engine()
            beliefs = study.ei.public_beliefs(view, study.ei.projection(view), prior, 8)
            projection = study.ei.projection(view)
            depth = risk.DEPTH
            winners = []
            for subset in SUBSETS:
                ids = [*core, *(others[j] for j in subset)]
                orders = [study.ei.text_choice(view, pairs[j].tolist()).removeprefix("/choose ") for j in ids]
                worlds = engine.forecast(projection, orders, beliefs, len(depth))
                assert len(worlds) == 8
                values = study.ei.backed_up_values(worlds, beta, len(depth)) @ depth
                np.testing.assert_allclose(values[:6], base["values"][:6], atol=1e-9, rtol=0)
                winners.append(pairs[ids[int(np.argmax(values))]].tolist())
            ref = original.custom(model, raw, view, seed, prior, beta, study.FREE, {}, False)
            assert winners[0] == ref["action"]
            missing = [list(a) for a in dict.fromkeys(map(tuple, winners)) if list(a) not in row["actions"]]
            assert len(missing) <= 1
            result.update(winners=winners, missing=missing)
            return base
        with patch.object(league, "plan", collect):
            choose(match, match.view, data.batch_obs(match.obs()))
        league.write_locked(trace_path(row), dict(index=row["index"], digest=row["digest"], **result))
    finally:
        match.battle.close()


def finish(job):
    row, draw = job
    missing = data.read(trace_path(row))["missing"]
    if not missing or terminal_path(row, draw).exists():
        return
    # The first action is repeated as an exact check of the restored RNG and opponent state.
    actions = [row["actions"][0], *missing]
    with patch.object(study.base, "rootfile", study.rootfile), patch.object(study.base, "endfile", terminal_path), patch.object(study.base, "RUN", study.RUN), patch.object(study.base, "key", study.key):
        study.base.finish((dict(row, forecast=study.PARENT, actions=actions), draw))


def main(stage, jobs):
    rows = data.read(study.OUT / "boards.json")
    if stage == "trace":
        files = [Path(__file__), OUT / "protocol.md", study.OUT / "returns.json", study.OUT / "boards.json", risk.OUT / "inputs.json"]
        league.write_locked(OUT / "inputs.json", dict(matrix=fresh_matrix(), hashes={str(p.relative_to(data.ROOT)): league.v1.filehash(p) for p in files}))
        study.exp.pool(trace, [r for r in rows if not trace_path(r).exists()], jobs)
        traces = [data.read(trace_path(r)) for r in rows]
        league.write_locked(OUT / "traces.json", traces)
        print("restored", len(traces), "missing core moves", sum(bool(t["missing"]) for t in traces), flush=True)
        return
    archived = {r["index"]: np.asarray(r["scores"]) for r in data.read(study.OUT / "returns.json")["rows"]}
    tasks = [(r, d) for r in rows if data.read(trace_path(r))["missing"] for d in range(6)]
    study.exp.pool(finish, [t for t in tasks if not terminal_path(*t).exists()], jobs)
    returns = []
    for row in rows:
        t = data.read(trace_path(row))
        scores = archived[row["index"]]
        actions = row["actions"] + t["missing"]
        if t["missing"]:
            extra = [data.read(terminal_path(row, d)) for d in range(6)]
            assert all(x["digest"] == row["digest"] and x["draw"] == d for d,x in enumerate(extra))
            z = np.array([x["scores"] for x in extra])
            np.testing.assert_array_equal(z[:, 0], scores[:, 0])
            scores = np.column_stack((scores, z[:, 1]))
        ids = [actions.index(a) for a in t["winners"]]
        returns.append(dict(index=row["index"], actions=t["winners"], executed=scores[:, ids].tolist()))
    league.write_locked(OUT / "returns.json", dict(rows=returns, added_games=len(tasks)*2))
    print("verified", len(returns), "search-winner tables and", len(tasks), "exact repeated endings", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("trace", "end"))
    parser.add_argument("--jobs", type=int, default=18)
    args = parser.parse_args()
    data.init()
    main(args.stage, args.jobs)

