"""Collect public transformer action features and matched native endings for a frozen proposer."""
import argparse
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_expanded_proposer_replication as replication

model, data, league, s = replication.m, replication.data, replication.league, replication.s
p = model.p
NAME = "sketch5-mb-contextual-move-critic"
OUT, RUN = data.ROOT/"results"/NAME, data.ROOT/"runs"/NAME
BASE = model.BASE
TRAIN_DRAWS = tuple(range(80,84))
HELD_DRAWS = tuple(range(90,96))


def pair(row):
    return tuple(sorted((row["own"],row["foe"])))


def lock():
    pools=data.read(s.OUT/"inputs.json")
    train,valid=sorted(pools["training_teams"]),sorted(pools["validation_teams"])
    dev=data.read(league.v1.OUT/"development.json")
    reserve=data.read(league.v1.OUT/"rosters.json")
    banks=(train,valid,dev["a"]+dev["b"],reserve["test_a"]+reserve["test_b"])
    hashes=[{league.v1.filehash(data.ROOT/f) for f in bank} for bank in banks]
    assert all(not a&b for a,b in combinations(hashes,2))
    archived=data.read(model.OUT/"inputs.json")["training"]
    avoid={pair(r) for r in data.read(p.broad.OUT/"inputs.json")["training"]}
    avoid.update(pair(r) for r in data.read(model.pilot.OUT/"inputs.json")["fixtures"])
    for parent in (replication.OUT,model.OUT,p.OUT):
        avoid.update(pair(r) for r in data.read(parent/"inputs.json")["matrix"])
    used=set()
    valid_set=set(valid)
    for f in sorted((data.ROOT/"results").glob("sketch5-mb-*/inputs.json")):
        if f.parent==OUT:continue
        doc=data.read(f)
        if not isinstance(doc,dict):continue
        for field in ("matrix","cases"):
            seq=doc.get(field)
            if not isinstance(seq,list):continue
            for r in seq:
                if isinstance(r,dict) and r.get("own") in valid_set and r.get("foe") in valid_set:
                    used.add((r.get("seed"),r.get("op"),pair(r)))
    rng=np.random.default_rng(91038251)
    def sample(bank,k,op):
        for _ in range(20000):
            own,foe=rng.choice(bank,2,replace=False).tolist()
            item=tuple(sorted((own,foe)))
            if item not in avoid and (k,op,item) not in used:
                avoid.add(item)
                return own,foe
        raise RuntimeError("Ran out of distinct source matchups")
    groups={}
    for kind,bank,start,light,champ in (("training",train,1000,12,30),("held",valid,2000,2,7)):
        rows=[]
        for k in data.SEEDS:
            for op in league.OPPONENTS:
                for rep in range(champ if op in league.OLD else light):
                    i=start+len(rows)
                    own,foe=sample(bank,k,op)
                    rows.append(dict(index=i,seed=k,op=op,own=own,foe=foe,seat=("p1","p2")[(rep+k)%2],
                                     sim=2011020000+53*i))
        groups[kind]=rows
    template=data.read(replication.OUT/"inputs.json")["matrix"]
    matrix=[]
    for i in range(128):
        a,b=template[2*i:2*i+2]
        own,foe=sample(valid,a["seed"],a["op"])
        for d,base in enumerate((a,b)):
            matrix.append(dict(base,own=(own,foe)[d],foe=(foe,own)[d],sim=2015020000+53*i+d))
    assert len(groups["training"])==384 and len(groups["held"])==80 and len({pair(r) for r in matrix})==128
    files=[Path(__file__),Path(model.__file__),OUT/"protocol.md",model.OUT/"inputs.json",
           replication.OUT/"inputs.json",league.OUT/"weights.json",
           *[s.actor.ckpt(k,s.original.fit.TARGET,s.actor.UPDATES) for k in data.SEEDS]]
    for row in archived:
        files.append(model.rootfile(row["index"]))
        files.extend(model.drawpath(row["index"],d) for d in model.DRAWS)
    league.write_locked(OUT/"inputs.json",dict(**groups,archive=archived,matrix=matrix,
        hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files}))


def rootfile(i):
    return RUN/"roots"/f"{i}.pkl.gz"


def drawpath(i,d):
    return RUN/"endings"/f"{i}-{d}.json"


@torch.no_grad()
def contextual(raw,view,actions):
    with torch.random.fork_rng(devices=[]):
        ref=s.actor.frozen(2,s.original.fit.TARGET,s.actor.UPDATES)
        frame=s.actor.frame(2,{k:v[0].numpy() for k,v in raw.items()},view,only=actions)
        stored=[]
        with ref.head.joint[-1].register_forward_pre_hook(lambda module,args:stored.append(args[0].detach())):
            ref([frame])
        assert len(stored)==1
        h=stored[0][0].numpy()
        assert h.shape==(len(actions),96) and np.isfinite(h).all()
        diff=h-h[:1]
        return np.column_stack((diff,diff*h[:1])).astype(np.float32)


def archived(row):
    i=row["index"]
    old=data.load_gzip(model.rootfile(i))
    board=p.source_board(i)
    m=data.Match(independent=True)
    try:
        league.league_opponent(m,row["op"],row["own"],row["foe"])
        m.reset(row["own"],row["foe"],row["sim"],row["seat"],preview="native")
        assert (m.lineup,m.opponent.lineup)==(row["lineup"],row["opp_lineup"])
        for step in board["prefix"]:m.battle.step(step["choices"])
        assert data.old.digest(m.obs())==old["digest"]==board["digest"]
        raw=data.batch_obs(m.obs())
        deep=np.stack([contextual(raw,m.view,acts) for acts in old["actions"]])
        data.save_gzip(rootfile(i),dict(digest=old["digest"],actions=old["actions"],public=old["features"],
                       latent=deep,prior=old["prior"],row=row))
    finally:
        m.battle.close()


def play(row):
    i=row["index"]
    m=data.Match(independent=True)
    try:
        league.league_opponent(m,row["op"],row["own"],row["foe"])
        player=p.previous.Player(row["seed"],row["own"],row["foe"],BASE,{})
        m.reset(row["own"],row["foe"],row["sim"],row["seat"],preview="native")
        torch.manual_seed(row["sim"]+700000000)
        turn=0;offers=0;best=b"";board=None
        while True:
            raw=data.batch_obs(m.obs())
            action,packet=model.observe(player,m,m.view,raw)
            if packet is not None and int((packet["prior"]>0).sum())>1:
                offers+=1
                key=s.digest("critic-turn",i,turn)
                if key>best:
                    z=contextual(raw,m.view,packet["actions"])
                    board=dict(digest=data.old.digest(m.obs()),turn=m.battle.turn,frame=turn,
                               prefix=m.battle.input_log[2:].copy(),actions=[packet["actions"]],
                               public=packet["features"][None],latent=z[None],prior=packet["prior"][None])
                    best=key
            done,reward=m.step(action)
            if done:break
            turn+=1
        metadata=dict(row, lineUpCheck=True, lineup=m.lineup,opp_lineup=m.opponent.lineup)
        data.save_gzip(rootfile(i),dict(board=board,row=metadata,offers=offers,reward=reward))
    finally:
        m.battle.close()


def capture(kind,jobs):
    cfg=data.read(OUT/"inputs.json")
    rows=cfg[kind]
    s.old.exp.pool(archived if kind=="archive" else play,[r for r in rows if not rootfile(r["index"]).exists()],jobs)
    kept=[]
    for r in rows:
        pkg=data.load_gzip(rootfile(r["index"]))
        assert all(pkg["row"][k]==v for k,v in r.items())
        kept.append(dict(pkg["row"],eligible=kind=="archive" or pkg["board"] is not None))
    league.write_locked(OUT/(kind+"-boards.json"),kept)


@lru_cache(maxsize=32)
def source_board(i):
    return data.load_gzip(rootfile(i))["board"]


def collect(job):
    with (patch.object(p,"source_board",source_board),patch.object(p,"drawpath",drawpath),
          patch.object(p.pilot.old,"Player",model.Incumbent)):
        p.run_draw(job)


def endings(kind,jobs):
    rows=data.read(OUT/(kind+"-boards.json"))
    draws=TRAIN_DRAWS if kind=="training" else HELD_DRAWS
    tasks=[(r,d) for r in rows if r["eligible"] for d in draws]
    rng=np.random.default_rng(171031)
    s.old.exp.pool(collect,[tasks[i] for i in rng.permutation(len(tasks)) if not drawpath(tasks[i][0]["index"],tasks[i][1]).exists()],jobs)
    total=0
    for r in rows:
        if not r["eligible"]:continue
        b=source_board(r["index"])
        for d in draws:
            rec=data.read(drawpath(r["index"],d))
            assert (rec["index"],rec["draw"],rec["digest"])==(r["index"],d,b["digest"])
            physical={}
            for act,score in zip(b["actions"][0],rec["scores"][0],strict=True):
                assert score in (0,.5,1) and physical.setdefault(tuple(act),score)==score
            assert len(physical)==rec["games"]
            total+=len(physical)
    league.write_locked(OUT/(kind+"-counts.json"),dict(scheduled=len(rows),eligible=sum(r["eligible"] for r in rows),draws=len(draws),native_endings=total))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("lock","archive","training","held","training-ends","held-ends"))
    parser.add_argument("--jobs",type=int,default=32)
    args=parser.parse_args();data.init()
    if args.stage=="lock":lock()
    elif args.stage.endswith("-ends"):endings(args.stage.split("-")[0],args.jobs)
    else:capture(args.stage,args.jobs)

