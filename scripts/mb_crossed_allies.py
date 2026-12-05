"""Collect complete two-by-two allied action experiments on the incumbent's trajectories."""
import argparse
import functools
import hashlib
import multiprocessing
import struct
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_reply_decode as incumbent
import mb_privileged_joint_data as embedding
import mb_reply_return_gate as replay
import resume_mb_joint_policy_calibration as compatibility
from vgc_posttrain import players

data = incumbent.data
league = data.league
NAME = "sketch5-mb-crossed-allies"
OUT = data.ROOT / "results" / NAME
RUN = data.ROOT / "runs" / NAME
DRAWS = 8
ARMS = ("crossedally", "crossedpair")


def initialize():
    # This worker runs training fixtures only. Redirect the existing fallback audit.
    compatibility.study.RUN = RUN
    compatibility.init()


def fixtures():
    bank = data.fixture_bank()
    rng = np.random.default_rng(79202061)
    rows = []
    for held, count in ((False, 48), (True, 20)):
        for opponent in league.OPPONENTS[-2:]:
            group = [r for r in bank if r["op"] == opponent and r["validation"] == held]
            rows.extend(group[k] for k in rng.permutation(len(group))[:count])
    assert len(rows) == 136 and len({r["index"] for r in rows}) == len(rows)
    return rows


def alternatives(actions, scores, winner):
    # Order cells as incumbent, change right, change left, change both.
    loc = {tuple(a): i for i, a in enumerate(actions)}
    a, b = actions[winner]
    options = []
    for i, (c, d) in enumerate(actions):
        if c == a or d == b or (a, d) not in loc or (c, b) not in loc:
            continue
        ids = [winner, loc[a, d], loc[c, b], i]
        u, v, w, z = np.asarray(scores)[ids]
        interaction = abs(u - v - w + z)
        preference_flip = ((u-v)*(w-z) < -1e-8) or ((u-w)*(v-z) < -1e-8)
        priority = (int(preference_flip), float(interaction / (.10 + u-min(v,w,z))),
                    float(max(v,w,z)-u))
        options.append((priority, ids))
    return options


def root_file(i):
    return RUN / "roots" / f"{i}.pkl.gz"


def ending_file(i, key, draw):
    return RUN / "endings" / f"{i}-{key}-{draw}.json"


def archive(r, record):
    keep = {}
    for label, selected in record.pop("selected").items():
        if selected is None:
            continue
        board, (priority, ids) = selected
        key = str(board["request"]) + "_" + "_".join(map(str, ids))
        if key in keep:
            keep[key]["strata"].append(label)
            continue
        actions = [board["shortlist"][i] for i in ids]
        keep[key] = {k:v for k,v in board.items() if k != "raw"}
        keep[key].update(strata=[label], ids=ids, priority=priority, actions=actions,
                         orders=[board["short_orders"][i] for i in ids],
                         scores=np.asarray(board["all_scores"])[ids].tolist(),
                         embeddings={s:embedding.semantic(s,board["raw"],actions) for s in data.SEEDS})
    data.save_gzip(root_file(r["index"]), {**r, **record, "boards":keep})


@torch.no_grad()
def collect(r):
    if root_file(r["index"]).exists():
        return
    own, foe, seat, op, seed = (r[k] for k in ("own","foe","seat","op","seed"))
    sim = 1859270000 + 47*r["index"]
    actor = incumbent.policy(seed,own,foe,"modalreply")
    match = data.Match()
    league.league_opponent(match,op,own,foe)
    match.reset(own,foe,sim,seat,preview="native")
    torch.manual_seed(sim+700000000)
    rng = np.random.default_rng([79202062,sim])
    requests = searched = eligible = rectangles = 0
    targeted = random = None
    while True:
        public = match.obs()
        raw = data.batch_obs(public)
        audit = {}
        def capture(*args):
            result = data.ORIGINAL_PLANNER(*args)
            if result["ids"] is not None:
                actions = result["pairs"][result["ids"]].tolist()
                scores = result["values"] + result["gap"]
                winner = actions.index(result["action"])
                assert scores[winner] >= max(scores)-1e-7
                audit.update(actions=actions,scores=scores,
                             options=alternatives(actions,scores,winner))
            return result
        with patch.object(league,"plan",capture):
            action = actor(match,match.view,raw)
        if audit:
            searched += 1
        if audit.get("options"):
            eligible += 1
            options = audit["options"]
            rectangles += len(options)
            best = max(options,key=lambda o:o[0])
            use_best = targeted is None or best[0] > targeted[1][0]
            use_random = rng.integers(eligible) == 0
            if use_best or use_random:
                board = dict(request=requests,turn=match.battle.turn,raw=raw,
                             prefix=match.battle.input_log[2:].copy(),digest=data.old.digest(public),
                             shortlist=audit["actions"],all_scores=audit["scores"].tolist(),
                             short_orders=[league.text_choice(match.view,a).removeprefix("/choose ")
                                           for a in audit["actions"]])
                if use_best:
                    targeted = (board,best)
                if use_random:
                    random = (board,options[int(rng.integers(len(options)))])
        done, reward = match.step(action)
        requests += 1
        if done:
            break
    archive(r,dict(sim=sim,reward=reward,requests=requests,searched=searched,eligible=eligible,
                   rectangles=rectangles,lineup=match.lineup,opponent_lineup=match.opponent.lineup,
                   selected={"targeted":targeted,"random":random}))


@functools.lru_cache(maxsize=24)
def root(i):
    return data.load_gzip(root_file(i))


@torch.no_grad()
def finish(task):
    i, key, draw = task
    dest = ending_file(i,key,draw)
    if dest.exists():
        return
    row = root(i)
    board = row["boards"][key]
    own, foe, seat, op, seed, sim = (row[k] for k in ("own","foe","seat","op","seed","sim"))
    actor = incumbent.policy(seed,own,foe,"modalreply")
    with patch.object(data.old.probe,"RUN",RUN):
        match = data.old.probe.branch_match()
    match.opponent = players()[1]
    league.league_opponent(match,op,own,foe)
    digest = hashlib.sha256(f"crossed-pair-{sim}-{board['request']}-{draw}".encode()).digest()
    scores = []
    for action in board["actions"]:
        match.reset(own,foe,sim,seat,preview="native")
        assert (match.lineup,match.opponent.lineup) == (row["lineup"],row["opponent_lineup"])
        for step in board["prefix"]:
            assert step["op"] == "step"
            match.battle.step(step["choices"])
        assert match.battle.turn == board["turn"] and replay.observation(match) == board["digest"]
        match.requests = len(board["prefix"])
        match.battle._call(dict(op="reseed",seed=list(struct.unpack("<4H",digest[:8]))))
        policy_seed = int.from_bytes(digest[8:12],"little")
        torch.manual_seed(policy_seed)
        match.opponent.generator.manual_seed(policy_seed)
        done, reward = match.step(action)
        while not done:
            done,reward = match.step(actor(match,match.view,data.batch_obs(match.obs())))
        scores.append((1+reward)/2)
    league.v1.save(dest,dict(index=i,key=key,draw=draw,digest=board["digest"],
                             orders=board["orders"],scores=scores))


def run_pool(func, tasks, jobs):
    rng = np.random.default_rng(79202063)
    with ProcessPoolExecutor(jobs,mp_context=multiprocessing.get_context("spawn"),
                             initializer=initialize) as pool:
        futures = [pool.submit(func,tasks[i]) for i in rng.permutation(len(tasks))]
        from concurrent.futures import as_completed
        for n,future in enumerate(as_completed(futures),1):
            future.result()
            if n%32 == 0 or n == len(tasks):
                print(n,"/",len(tasks),flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage",choices=("roots","endings"))
    ap.add_argument("--jobs",type=int,default=40)
    args = ap.parse_args()
    RUN.mkdir(parents=True,exist_ok=True)
    cases = fixtures()
    refs = [Path(__file__), OUT/"protocol.md", Path(compatibility.__file__),Path(embedding.__file__),
            *[incumbent.OUT/"versions"/f"modalreply-{s}.json" for s in data.SEEDS]]
    league.write_locked(OUT/"inputs.json",dict(fixtures=cases,draws=DRAWS,
        files={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs}))
    if args.stage == "roots":
        run_pool(collect,[r for r in cases if not root_file(r["index"]).exists()],args.jobs)
        roots = [root(r["index"]) for r in cases]
        matrix = [{k:v for k,v in r.items() if k!="boards"} |
                  {"boards":[dict(key=k,turn=b["turn"],request=b["request"],strata=b["strata"],
                                  actions=b["actions"],orders=b["orders"],digest=b["digest"]) for k,b in r["boards"].items()]}
                  for r in roots]
        league.write_locked(OUT/"collection.json",dict(fixtures=matrix))
        print("eligible",sum(r["eligible"] for r in roots),"of",sum(r["requests"] for r in roots),
              "distinct sampled rectangles",sum(len(r["boards"]) for r in roots),flush=True)
    else:
        with patch.object(data.old.probe,"RUN",RUN):
            data.old.probe.write_bridge()
        tasks = [(r["index"],k,d) for r in cases for k in root(r["index"])["boards"]
                 for d in range(DRAWS) if not ending_file(r["index"],k,d).exists()]
        run_pool(finish,tasks,args.jobs)


if __name__ == "__main__":
    main()

