"""Build matched terminal data for complementary PPO move proposals against the champions."""
import argparse
import struct
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import eval_mb_terminal_override as incumbent
import mb_augmented_joint_actor as recent

parent, s, data, league = incumbent.study.parent, incumbent.s, incumbent.data, incumbent.league
NAME="sketch5-mb-champion-proposal-coverage"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
BASE,DIVERSE,MEAN,COVER=incumbent.study.DEEP,"tacticaldiverseproposal","meanpairproposal","coveredpairproposal"
ARMS=(BASE,DIVERSE,MEAN,COVER)
ORIGINAL=s.old.proposals
CHAMPIONS=league.OPPONENTS[-2:]


def lock():
    core=data.read(s.OUT/"inputs.json")
    prior=data.read(incumbent.study.OUT/"inputs.json")
    groups=[prior["matrix"],prior["cases"],core["matrix"],core["cases"],data.read(recent.OUT/"inputs.json")["matrix"],
            data.read(parent.OUT/"native-order-lock.json")["training"],data.read(parent.OUT/"native-order-lock.json")["matrix"],
            data.fixture_bank(),s.old.base.matrix(),s.old.matrix(),s.prior.fresh_matrix(),
            data.read(incumbent.study.credit.OUT/"inputs.json")["matrix"],data.read(incumbent.study.credit.replication.OUT/"inputs.json")["matrix"]]
    used={tuple(sorted((r["own"],r["foe"]))) for group in groups for r in group}
    dev=data.read(league.v1.OUT/"development.json")
    hold=data.read(league.v1.OUT/"rosters.json")
    pools=[core["training_teams"],core["validation_teams"],dev["a"]+dev["b"],hold["test_a"]+hold["test_b"]]
    fingerprints=[{league.v1.filehash(data.ROOT/t) for t in row} for row in pools]
    assert all(fingerprints[i].isdisjoint(fingerprints[j]) for i in range(4) for j in range(i))
    rng=np.random.default_rng(47251631)
    def pair(pool):
        for _ in range(100000):
            a,b=rng.choice(pool,2,replace=False).tolist()
            k=tuple(sorted((a,b)))
            if k not in used:
                used.add(k)
                return a,b
        raise ValueError("not enough unused roster pairs")
    cases=[]
    for val,num in ((False,16),(True,8)):
        for k in data.SEEDS:
            for j,op in enumerate(CHAMPIONS):
                for rep in range(num):
                    a,b=pair(pools[int(val)])
                    i=len(cases)
                    cases.append(dict(index=i,seed=k,op=op,validation=val,own=a,foe=b,sim=1812780000+37*i,seat=("p1","p2")[(k+j+rep)%2]))
    matrix=[]
    for i in range(64):
        a,b=pair(pools[1])
        for j,(own,foe) in enumerate(((a,b),(b,a))):
            matrix.append(dict(prior["matrix"][2*i+j],own=own,foe=foe,sim=1819790000+37*i+j))
    files=[Path(__file__),OUT/"protocol.md",incumbent.study.OUT/"game-lock.json",s.old.OUT/"inputs.json",
           league.OUT/"weights.json",*[incumbent.fit.path(seed,BASE) for seed in data.SEEDS]]
    league.write_locked(OUT/"inputs.json",dict(cases=cases,matrix=matrix,hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files}))


def command_signature(command):
    words=command.split()
    if len(words)==1:return (words[0],words[0],"")
    if words[0]=="switch":return ("switch",command,"")
    move=words[1]
    target=next((w for w in words[2:] if w.lstrip("-").isdigit()),"auto")
    if move in ("protect","detect","spikyshield","silktrap","kingsshield","banefulbunker"):family="protect"
    elif move in ("tailwind","trickroom","icywind","electroweb"):family="speed"
    elif move in ("fakeout","ragepowder","followme","wideguard","helpinghand"):family="support"
    else:family="move"
    return family,move,target


def pool(seed,raw,view,ordinary,pairs,original):
    if len(original)<2 or len(pairs)<len(ordinary)+6:return None
    actual,z=s.old.ppo.exact_scores(seed,raw,view,True)
    assert torch.equal(actual,pairs)
    excluded=set(ordinary)
    ranked=[int(i) for i in np.argsort(-z,kind="stable") if i not in excluded][:48]
    if len(ranked)<6:return None
    top=list(original[:2])
    assert len(set(top))==2 and set(top).issubset(ranked)
    keys={i:[command_signature(c.strip()) for c in league.text_choice(view,pairs[i].tolist()).removeprefix("/choose ").split(",")] for i in ranked}
    # Require options to retain PPO support while covering distinct combinations of switch, target and move.
    def distance(i,j):
        return sum(1.35*(x[0]!=y[0])+.75*(x[1]!=y[1])+.55*(x[2]!=y[2]) for x,y in zip(keys[i],keys[j],strict=True))
    for _ in range(4):
        i=max((i for i in ranked if i not in top),key=lambda i:min(distance(i,j) for j in top)-.052*ranked.index(i))
        top.append(i)
    scores=np.asarray(z[top],np.float32)
    return top,scores


def rootfile(i):return RUN/"boards"/f"{i}.pkl.gz"


@torch.no_grad()
def collect(r):
    if rootfile(r["index"]).exists():return
    m=data.Match()
    league.league_opponent(m,r["op"],r["own"],r["foe"])
    ref=incumbent.policy(r["seed"],BASE,r["own"],r["foe"],{})
    m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
    torch.manual_seed(r["sim"]+700000000)
    saved=None;best=b"";eligible=0
    for t in range(600):
        obs=m.obs();key=s.digest("coverage-pick",r["index"],t)
        packet={}
        def proposals(seed,raw,view,ordinary,pairs):
            original=ORIGINAL(seed,raw,view,ordinary,pairs)
            if len(pairs)>=len(ordinary)+6 and len(original)>=2:
                packet["offered"]=True
                if key>best:
                    candidate=pool(seed,raw,view,ordinary,pairs,original)
                    assert candidate is not None
                    ids,z=candidate
                    acts=pairs[ids].tolist()
                    frame=s.actor.frame(seed,{k:v[0].numpy() for k,v in raw.items()},view,only=acts)
                    packet.update(actions=acts,prior=z,frame=frame)
            return original
        with patch.object(s.old,"proposals",proposals):
            action=ref(m,m.view,data.batch_obs(obs))
        if packet.get("offered"):
            eligible+=1
            if key>best:
                best=key
                actual=np.asarray(action).tolist()
                actions=[actual,*packet["actions"]]
                saved=dict(request=t,turn=m.battle.turn,digest=data.old.digest(obs),prefix=m.battle.input_log[2:].copy(),
                           actions=actions,orders=[league.text_choice(m.view,a).removeprefix("/choose ") for a in actions],
                           frame=packet["frame"],prior=packet["prior"])
        done,reward=m.step(action)
        if done:break
    assert done
    data.save_gzip(rootfile(r["index"]),dict(fixture=r,board=saved,eligible=eligible,lineup=m.lineup,opp_lineup=m.opponent.lineup))


def roots(jobs):
    cases=data.read(OUT/"inputs.json")["cases"]
    order=np.random.default_rng(24028).permutation(len(cases))
    s.old.exp.pool(collect,[cases[j] for j in order if not rootfile(cases[j]["index"]).exists()],jobs)
    rows=[]
    for r in cases:
        g=data.load_gzip(rootfile(r["index"]));b=g["board"]
        assert g["fixture"]==r
        rows.append(dict(**r,eligible=g["eligible"],lineup=g["lineup"],opp_lineup=g["opp_lineup"],
                         board=None if b is None else {k:b[k] for k in ("turn","request","digest","actions","orders")}))
    league.write_locked(OUT/"boards.json",rows)
    print("retained",sum(r["board"] is not None for r in rows),"of",len(rows),flush=True)


def endfile(i,d):return RUN/"terminal"/f"{i}-{d}.json"


def ending(job):
    r,d=job
    i=r["index"];dest=endfile(i,d)
    if dest.exists():return
    g=data.load_gzip(rootfile(i));b=g["board"]
    with patch.object(data.old.probe,"RUN",s.RUN):m=data.old.probe.branch_match()
    m.opponent=s.players()[1]
    league.league_opponent(m,r["op"],r["own"],r["foe"])
    ref=incumbent.policy(r["seed"],BASE,r["own"],r["foe"],{})
    key=s.digest("coverage-draw",i,b["request"],d)
    results={}
    for a in b["actions"]:
        if tuple(a) in results:continue
        m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
        assert (m.lineup,m.opponent.lineup)==(r["lineup"],r["opp_lineup"])
        for t in b["prefix"]:m.battle.step(t["choices"])
        assert m.battle.turn==b["turn"] and data.old.digest(m.obs())==b["digest"]
        m.requests=len(b["prefix"])
        m.battle._call(dict(op="reseed",seed=list(struct.unpack("<4H",key[:8]))))
        rng=int.from_bytes(key[8:12],"little")
        torch.manual_seed(rng);m.opponent.generator.manual_seed(rng)
        done,reward=m.step(a)
        while not done:done,reward=m.step(ref(m,m.view,data.batch_obs(m.obs())))
        assert reward in (-1,0,1)
        results[tuple(a)]=(1+reward)/2
    league.write_locked(dest,dict(index=i,draw=d,digest=b["digest"],scores=[results[tuple(a)] for a in b["actions"]],battles=len(results)))


def endings(jobs):
    roots=[r for r in data.read(OUT/"boards.json") if r["board"]]
    tasks=[(r,d) for r in roots for d in range(6 if r["validation"] else 4)]
    remaining=[t for t in tasks if not endfile(t[0]["index"],t[1]).exists()]
    rng=np.random.default_rng(456937)
    s.old.exp.pool(ending,[remaining[i] for i in rng.permutation(len(remaining))],jobs)
    rows=[data.read(endfile(r["index"],d)) for r,d in tasks]
    for (r,d),x in zip(tasks,rows,strict=True):assert (r["index"],d,r["board"]["digest"])==(x["index"],x["draw"],x["digest"])
    league.write_locked(OUT/"returns.json",dict(rows=rows,games=sum(x["battles"] for x in rows)))
    print(sum(x["battles"] for x in rows),"native terminal games",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("lock","roots","end"));p.add_argument("--jobs",type=int,default=40)
    a=p.parse_args();data.init();RUN.mkdir(parents=True,exist_ok=True)
    if a.stage=="lock":lock()
    elif a.stage=="roots":roots(a.jobs)
    else:endings(a.jobs)

