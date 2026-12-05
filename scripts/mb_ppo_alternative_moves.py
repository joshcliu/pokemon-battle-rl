"""Explore legal joint PPO proposals outside the eight moves considered by the incumbent."""
import argparse
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_public_proposal_returns as base
import mb_ppo_shortlist as ppo

data,league,exp,ei=base.data,base.league,base.exp,ppo.actor.ei
NAME="sketch5-mb-ppo-alternative-moves"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
PARENT=base.FROZEN
PLAIN="originalnoprior"
WIDE="alternateppo"
FREE="alternatepponoprior"
TRAINED="returntrainedalternateppo"
TRAINFREE="returntrainedalternatenoprior"
ARMS=(PARENT,PLAIN,WIDE,FREE,TRAINED,TRAINFREE)
TEMP=1.5


def key(*parts):
    return hashlib.sha256("|".join(map(str,("ppo-alternatives",*parts))).encode()).digest()


def ordinary(pairs,lp,phi,scores):
    ranked=scores.argsort()[::-1].tolist()
    ids=list(dict.fromkeys([ranked[0],int(lp.argmax()),int(phi[:,0].argmax()),*ranked]))[:4]
    acts=pairs.numpy()
    while len(ids)<min(8,len(acts)):
        dist=(acts[:,None,:]!=acts[ids][None,:,:]).sum(2).min(1)
        z=scores+.8*dist;z[ids]=-np.inf
        ids.append(int(z.argmax()))
    return ids


def proposals(seed,raw,view,ids,pairs):
    all_pairs,z=ppo.exact_scores(seed,raw,view,True)
    assert torch.equal(all_pairs,pairs)
    keep=set(ids);ranked=[int(i) for i in np.argsort(-z,kind="stable") if i not in keep][:32]
    if len(ranked)<=1:return ranked
    obs={k:v[0].detach().numpy() for k,v in raw.items()}
    rng=np.random.default_rng(int.from_bytes(key(data.old.digest(obs),seed)[:8],"little"))
    rest=np.asarray(ranked[1:])
    order=np.argsort(-(z[rest]/TEMP+rng.gumbel(size=len(rest))),kind="stable")
    sample=[ranked[0],*rest[order[:3]].tolist()]
    return sorted(sample,key=lambda i:(-z[i],i))


def matrix():
    old=base.matrix()
    used={tuple(sorted((r["own"],r["foe"]))) for r in old}
    # Base.matrix already checks train, development and reserve fingerprints.
    # Retain its cell assignments and blacklist every earlier pair used by that constructor.
    earlier=[data.read(base.labels.OUT/"inputs.json")["matrix"],data.fixture_bank(),data.read(base.labels.games.study.OUT/"inputs.json")["matrix"],
             exp.inputs()["matrix"],data.old.pick_fixtures(),data.read(exp.games.OUT/"inputs.json")["matrix"],
             data.read(exp.previous.OUT/"inputs.json")["matrix"],data.read(base.labels.games.study.prior.OUT/"inputs.json")["matrix"]]
    used.update(tuple(sorted((r["own"],r["foe"]))) for group in earlier for r in group)
    rosters=sorted({r[k] for r in data.fixture_bank() if r["validation"] for k in ("own","foe")})
    rng=np.random.default_rng(6971206);rows=[]
    for i in range(len(old)//2):
        while True:
            a,b=rng.choice(rosters,2,replace=False).tolist();pair=tuple(sorted((a,b)))
            if pair not in used:break
        used.add(pair)
        for j,(own,foe) in enumerate(((a,b),(b,a))):
            rows.append(dict(old[2*i+j],own=own,foe=foe,sim=1412051000+37*i+j))
    return rows


def lock():
    with patch.object(data.old.probe,"RUN",RUN):bridge=data.old.probe.write_bridge()
    prior=data.read(base.OUT/"boards.json")
    fixtures=[{k:r[k] for k in ("index","seed","op","own","foe","seat","validation")} for r in prior]
    files=[Path(__file__),OUT/"protocol.md",base.OUT/"boards.json",bridge,base.labels.games.OUT/"verified.json",
           Path(ppo.__file__),*[ppo.actor.ckpt(s,ppo.TARGET,ppo.actor.UPDATES) for s in data.SEEDS]]
    league.write_locked(OUT/"inputs.json",dict(fixtures=fixtures,matrix=matrix(),hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files}))


def rootfile(r):return RUN/"roots"/f"{r['index']}.pkl.gz"
def endfile(r,j):return RUN/"end"/f"{r['index']}-{j}.json"


@torch.no_grad()
def collect(r):
    if rootfile(r).exists():return
    ref=base.previous.reply.policy(r["seed"],PARENT,r["own"],r["foe"],{})
    for rep in range(3):
        sim=1437000000+43*r["index"]+rep
        m=data.Match();league.league_opponent(m,r["op"],r["own"],r["foe"])
        m.reset(r["own"],r["foe"],sim,r["seat"],preview="native");torch.manual_seed(sim+700000000)
        best=None;board=None;eligible=0
        for t in range(600):
            raw=m.obs();tensor=data.batch_obs(raw)
            def capture(model,ob,view,seed,prior,beta):
                nonlocal eligible,best,board
                res=data.ORIGINAL_PLANNER(model,ob,view,seed,prior,beta)
                if res["ids"] is None or len(res["ids"])!=8 or len(res["pairs"])<12:return res
                eligible+=1;rank=key("turn",r["index"],rep,t)
                if best is not None and rank>=best:return res
                pairs,lp=ei.distribution(model,ob);phi=ei.mechanics(view,pairs);scores=lp.numpy()+phi@ei.fitted(seed)
                initial=ordinary(pairs,lp,phi,scores);assert initial==list(res["ids"])
                outside=proposals(seed,ob,view,initial,pairs)
                assert len(set(outside))==4 and set(initial).isdisjoint(outside)
                winner=initial[int((res["values"]+res["gap"]).argmax())]
                ids=list(dict.fromkeys([winner,*initial[-2:],*outside]))
                acts=[pairs[j].tolist() for j in ids]
                assert acts[0]==res["action"]
                board=dict(request=t,turn=m.battle.turn,prefix=m.battle.input_log[2:].copy(),digest=data.old.digest(raw),actions=acts,
                      orders=[league.text_choice(view,a).removeprefix("/choose ") for a in acts],original=[ids.index(j) for j in initial[-2:]],
                      outside=[ids.index(j) for j in outside],pool_ids=ids,total_legal=len(pairs),
                      frames={s:ppo.actor.frame(s,raw,view,only=[pairs[j].tolist() for j in outside]) for s in data.SEEDS})
                best=rank
                return res
            with patch.object(league,"plan",capture):a=ref(m,m.view,tensor)
            done,reward=m.step(a)
            if done:break
        assert done
        if board:break
    data.save_gzip(rootfile(r),dict(**r,sim=sim,rep=rep,lineup=m.lineup,opp_lineup=m.opponent.lineup,board=board,eligible=eligible))


def roots(jobs):
    rows=data.read(OUT/"inputs.json")["fixtures"]
    exp.pool(collect,[r for r in rows if not rootfile(r).exists()],jobs)
    saved=[]
    for r in rows:
        g=data.load_gzip(rootfile(r));b=g.pop("board")
        if b:saved.append(dict(**g,**{k:v for k,v in b.items() if k not in ("prefix","frames")}))
    assert all(any(r["op"]==o and r["validation"]==h for r in saved) for o in league.OPPONENTS for h in (False,True))
    league.write_locked(OUT/"boards.json",saved)
    print(len(saved),"boards; terminal games",sum(6*len(r["actions"]) for r in saved),flush=True)


def finish(t):
    r,j=t
    # Use the same replay, natural opponent and paired RNG as the two-proposal experiment.
    # These fixtures all continue with the frozen six-order incumbent.
    with patch.object(base,"RUN",RUN),patch.object(base,"rootfile",rootfile),patch.object(base,"endfile",endfile),patch.object(base,"key",key):
        base.finish((dict(r,forecast=PARENT),j))


def run(stage,jobs):
    RUN.mkdir(parents=True,exist_ok=True)
    if stage=="lock":return lock()
    if stage=="roots":return roots(jobs)
    rows=data.read(OUT/"boards.json")
    if stage=="smoke":
        for op in league.OPPONENTS:finish((next(r for r in rows if r["op"]==op),0))
        return
    tasks=[(r,j) for r in rows for j in range(6)]
    exp.pool(finish,[t for t in tasks if not endfile(*t).exists()],jobs)
    out=[]
    for r in rows:
        ds=[data.read(endfile(r,j)) for j in range(6)]
        assert all(x["digest"]==r["digest"] and x["draw"]==j and len(x["scores"])==len(r["actions"]) for j,x in enumerate(ds))
        out.append(dict(index=r["index"],scores=[x["scores"] for x in ds]))
    league.write_locked(OUT/"returns.json",dict(rows=out,games=sum(6*len(r["actions"]) for r in rows)))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("lock","roots","smoke","end"));p.add_argument("--jobs",type=int,default=40)
    a=p.parse_args();data.init();run(a.stage,a.jobs)

