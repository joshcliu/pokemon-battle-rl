"""Collect real counterfactual returns where deployed joint search and PPO disagree."""
import argparse
import struct
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_action_value_credit as credit
import mb_onpolicy_final_critic as parent

s, data, league = parent.s, parent.data, parent.league
NAME = "sketch5-mb-terminal-override"
OUT, RUN = data.ROOT/"results"/NAME, data.ROOT/"runs"/NAME
FIXED, PPO = parent.BASE, parent.ARMS[1]
LINEAR, DEEP = "publicterminaloverride", "jointterminaloverride"
ARMS = (FIXED, PPO, LINEAR, DEEP)


def lock():
    source = data.read(parent.OUT/"native-order-lock.json")
    pools = data.read(s.OUT/"inputs.json")
    train, held = pools["training_teams"], pools["validation_teams"]
    dev = data.read(league.v1.OUT/"development.json")
    confirm = data.read(league.v1.OUT/"rosters.json")
    sets = [{league.v1.filehash(data.ROOT/t) for t in group} for group in
            (train, held, dev["a"]+dev["b"], confirm["test_a"]+confirm["test_b"])]
    assert all(sets[i].isdisjoint(sets[j]) for i in range(4) for j in range(i))
    panels = (source["training"], source["matrix"], pools["cases"], pools["matrix"], data.fixture_bank(),
              s.old.base.matrix(), s.prior.fresh_matrix(), s.old.matrix(), data.read(credit.OUT/"inputs.json")["matrix"],
              data.read(credit.replication.OUT/"inputs.json")["matrix"],
              data.read(credit.replication.control.OUT/"inputs.json")["matrix"],data.read(s.prior.risk.OUT/"inputs.json")["matrix"])
    used = {tuple(sorted((r["own"],r["foe"]))) for rows in panels for r in rows}
    rng = np.random.default_rng(38464281)
    def pair(group):
        for _ in range(100000):
            a,b = rng.choice(group,2,replace=False).tolist()
            key = tuple(sorted((a,b)))
            if key not in used:
                used.add(key)
                return a,b
        raise ValueError("Unique matchup pool exhausted")
    matrix = []
    for i in range(64):
        a,b = pair(held)
        for d,(own,foe) in enumerate(((a,b),(b,a))):
            matrix.append(dict(source["matrix"][2*i+d],own=own,foe=foe,sim=1781010000+37*i+d))
    cases = []
    for val,counts in ((False,(10,10,10,25,25)),(True,(2,2,2,7,7))):
        for seed in data.SEEDS:
            for j,(op,count) in enumerate(zip(league.OPPONENTS,counts,strict=True)):
                for rep in range(count):
                    own,foe = pair(held if val else train)
                    i = len(cases)
                    cases.append(dict(index=i,seed=seed,op=op,own=own,foe=foe,validation=val,
                        rollin=(FIXED,PPO)[(rep+seed+j)%2],seat=("p1","p2")[(rep+seed)%2],sim=1783010000+37*i))
    files = [Path(__file__),OUT/"protocol.md",parent.OUT/"native-order-lock.json",league.OUT/"weights.json",
             *[parent.ckpt(seed,PPO,3) for seed in data.SEEDS]]
    league.write_locked(OUT/"inputs.json",dict(cases=cases,matrix=matrix,hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files}))
    print("Locked",len(cases),"roll-ins and",len(matrix),"full-game fixtures",flush=True)


def rootfile(i):
    return RUN/"roots"/f"{i}.pkl.gz"


@torch.no_grad()
def collect(r):
    dest = rootfile(r["index"])
    if dest.exists():return
    audit = {}
    net = parent.frozen(r["seed"],PPO,3)
    packet = {}
    def score(examples,shared):
        lp,v = net(examples,shared)
        assert len(examples)==1
        packet.update(example=examples[0],chosen=int(lp[0].argmax()),lp=lp[0].numpy().copy())
        if r["rollin"]==FIXED:
            return torch.tensor([[0.,-1.,-1.]]),v
        return lp,v
    m = data.Match()
    league.league_opponent(m,r["op"],r["own"],r["foe"])
    with patch.object(parent,"frozen",lambda *args:score):
        choose = parent.policy(r["seed"],PPO,3,r["own"],r["foe"],audit)
    m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
    torch.manual_seed(r["sim"]+700000000)
    best = None
    rank = b""
    offers = decisions = 0
    for request in range(600):
        obs = m.obs()
        packet.clear()
        action = choose(m,m.view,data.batch_obs(obs))
        if packet:
            decisions += 1
            k = packet["chosen"]
            example = packet["example"]
            pairs = example["frame"]["pairs"]
            assert np.array_equal(action,pairs[0 if r["rollin"]==FIXED else k])
            if k:
                offers += 1
                key = s.digest("override-pick",r["index"],request)
                if key>rank:
                    rank = key
                    orders = [pairs[j].tolist() for j in (0,k)]
                    best = dict(request=request,turn=m.battle.turn,example=example,challenger=k,
                        actions=orders,orders=[league.text_choice(m.view,a).removeprefix("/choose ") for a in orders],
                        digest=data.old.digest(obs),prefix=m.battle.input_log[2:].copy())
        done,reward = m.step(action)
        if done:break
    assert done and reward in (-1,0,1)
    data.save_gzip(dest,dict(fixture=r,board=best,decisions=decisions,offers=offers,
                             lineup=m.lineup,opp_lineup=m.opponent.lineup,score=(reward+1)/2))


def roots(jobs):
    cases = data.read(OUT/"inputs.json")["cases"]
    order = np.random.default_rng(849210).permutation(len(cases))
    s.old.exp.pool(collect,[cases[j] for j in order if not rootfile(cases[j]["index"]).exists()],jobs)
    rows = []
    for r in cases:
        g = data.load_gzip(rootfile(r["index"]))
        assert g["fixture"]==r
        b = g["board"]
        rows.append(dict(**r,**{k:g[k] for k in ("decisions","offers","lineup","opp_lineup")},
                         board=None if b is None else {k:b[k] for k in ("request","turn","challenger","actions","orders","digest")}))
    league.write_locked(OUT/"boards.json",rows)
    print("Disagreement boards",sum(r["board"] is not None for r in rows),"of",len(rows),flush=True)


def endfile(i,d):
    return RUN/"terminal"/f"{i}-{d}.json"


def ending(job):
    r,d = job
    i = r["index"]
    out = endfile(i,d)
    if out.exists():return
    b = data.load_gzip(rootfile(i))["board"]
    with patch.object(data.old.probe,"RUN",s.RUN):
        m = data.old.probe.branch_match()
    m.opponent = s.players()[1]
    league.league_opponent(m,r["op"],r["own"],r["foe"])
    ref = parent.policy(r["seed"],FIXED,3,r["own"],r["foe"],{})
    key = s.digest("override-draw",i,b["request"],d)
    scores = []
    for a in b["actions"]:
        m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
        assert (m.lineup,m.opponent.lineup)==(r["lineup"],r["opp_lineup"])
        for t in b["prefix"]:m.battle.step(t["choices"])
        assert m.battle.turn==b["turn"] and data.old.digest(m.obs())==b["digest"]
        m.requests = len(b["prefix"])
        m.battle._call(dict(op="reseed",seed=list(struct.unpack("<4H",key[:8]))))
        rng = int.from_bytes(key[8:12],"little")
        torch.manual_seed(rng)
        m.opponent.generator.manual_seed(rng)
        done,reward = m.step(a)
        while not done:
            done,reward = m.step(ref(m,m.view,data.batch_obs(m.obs())))
        assert reward in (-1,0,1)
        scores.append((1+reward)/2)
    league.write_locked(out,dict(index=i,draw=d,digest=b["digest"],scores=scores))


def endings(jobs):
    boards = [r for r in data.read(OUT/"boards.json") if r["board"]]
    tasks = [(r,d) for r in boards for d in range(8 if r["validation"] else 4)]
    order = np.random.default_rng(893547).permutation(len(tasks))
    s.old.exp.pool(ending,[tasks[j] for j in order if not endfile(tasks[j][0]["index"],tasks[j][1]).exists()],jobs)
    rows = []
    for r,d in tasks:
        row = data.read(endfile(r["index"],d))
        assert (row["index"],row["draw"],row["digest"])==(r["index"],d,r["board"]["digest"])
        assert len(row["scores"])==2 and set(row["scores"])<={0,.5,1}
        rows.append(row)
    league.write_locked(OUT/"returns.json",dict(rows=rows,games=2*len(rows)))
    print("Completed",2*len(rows),"terminal games",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=("lock","roots","end"))
    p.add_argument("--jobs",type=int,default=40)
    a = p.parse_args()
    data.init()
    RUN.mkdir(parents=True,exist_ok=True)
    if a.stage=="lock":lock()
    elif a.stage=="roots":roots(a.jobs)
    else:endings(a.jobs)

