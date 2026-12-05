"""Train the two public override decisions with cross-fitted downstream execution credit."""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import mb_first_disagreement as study

data,league,s,OUT=study.data,study.league,study.s,study.OUT
FIRST,UNIFORM="firstdisagreementheads","uniformdisagreementheads"
ARMS=(study.BASE,study.PPO,UNIFORM,FIRST)


def targets(i,b):
    vals=[data.read(study.endpoint(i,b["frame"],d)) for d in range(140,140+study.drawcount(b))]
    assert all(v["digest"]==b["digest"] for v in vals)
    return np.mean([v["scores"] for v in vals],axis=0)


def regression(rows,width):
    # Each row is a whole position. Resampling preserves correlations between its two shortlists.
    weights=data.read(league.OUT/"weights.json")["weights"]
    if not rows:return np.zeros((33,width))
    opponent={op:[r for r in rows if r["op"]==op] for op in weights}
    def estimate(group):
        xx=[];yy=[];ww=[]
        for op,items in group.items():
            for x in items:
                xx.extend(x["x"]);yy.extend(x["y"])
                ww.extend([weights[op]/len(items)/len(x["y"])]*len(x["y"]))
        design=np.array(xx,dtype=np.float64);response=np.array(yy);wt=np.array(ww);wt/=wt.sum()
        scale=np.sqrt(wt@design**2).clip(.001);z=design/scale
        return np.linalg.solve((z.T*wt)@z+np.eye(width),z.T@(wt*response))/scale
    result=[estimate(opponent)];rng=np.random.default_rng(1589317)
    cells={(op,k):[r for r in group if r["seed"]==k] for op,group in opponent.items() for k in data.SEEDS}
    for _ in range(32):
        sample={op:[] for op in opponent}
        for (op,k),cell in cells.items():
            if cell:sample[op].extend(cell[i] for i in rng.integers(len(cell),size=len(cell)))
        result.append(estimate(sample))
    return np.vstack(result)


def accepts(x,params):
    z=params@x
    return bool(z[0]-z[1:].std(ddof=1)>0)


def chooser_rows(boards):
    group=[]
    for r,b,q in boards:
        ids=[j for j in range(2) if b["actions"][j][0]!=b["actions"][j][1]]
        if ids:group.append(dict(index=r["index"],op=r["op"],seed=r["seed"],x=b["chooser"][ids],y=q[ids,1]-q[ids,0]))
    return group


def route(b,params):
    proposer,chooser=params
    j=int(b["offer_changed"] and accepts(b["proposer"],proposer))
    k=int(b["actions"][j][0]!=b["actions"][j][1] and accepts(b["chooser"][j],chooser))
    return j,k


def fit(kind,arm,rows):
    boards=[]
    for r in rows:
        if r["disagreements"]:
            b=study.rollout(r["index"])[kind]
            boards.append((r,b,targets(r["index"],b)))
    chooser=chooser_rows(boards);assignment={}
    for k in data.SEEDS:
        for op in league.OPPONENTS:
            cell=sorted((r for r,b,q in boards if r["seed"]==k and r["op"]==op),key=lambda r:s.digest("first-event-fold",r["index"]))
            for i,r in enumerate(cell):assignment[r["index"]]=i%4
    proposer=[];downstream_changes=0
    for fold in range(4):
        critic=regression([r for r in chooser if assignment[r["index"]]!=fold],233)
        for r,b,q in boards:
            if assignment[r["index"]]!=fold or not b["offer_changed"]:continue
            choices=[int(b["actions"][j][0]!=b["actions"][j][1] and accepts(b["chooser"][j],critic)) for j in range(2)]
            delta=q[1,choices[1]]-q[0,choices[0]]
            downstream_changes+=int(delta!=q[1,0]-q[0,0])
            proposer.append(dict(index=r["index"],op=r["op"],seed=r["seed"],x=[b["proposer"]],y=[delta]))
    assert boards
    fitted=(regression(proposer,len(boards[0][1]["proposer"])),regression(chooser,233))
    league.write_locked(OUT/(arm+".json"),dict(proposer=fitted[0].tolist(),chooser=fitted[1].tolist(),boards=len(boards),
                       proposer_boards=len(proposer),chooser_boards=len(chooser),changed_proposer_targets=downstream_changes,folds=assignment))


def train():
    rows=data.read(OUT/"training-rollins.json")
    files=[OUT/"inputs.json",OUT/"training-counts.json",OUT/"training-rollins.json",Path(__file__)]
    for r in rows:
        i=r["index"];files.append(study.recordpath(i))
        for frame,b in study.boards(i).items():files.extend(study.endpoint(i,frame,d) for d in range(140,140+study.drawcount(b)))
    league.write_locked(OUT/"fit-lock.json",study.h.j.manifest(files))
    for kind,arm in (("first",FIRST),("uniform",UNIFORM)):fit(kind,arm,rows)


@lru_cache(maxsize=2)
def heads(arm):
    d=data.read(OUT/(arm+".json"));return np.array(d["proposer"]),np.array(d["chooser"])


def policy(seed,arm,own,foe,audit):
    if arm in (study.BASE,study.PPO):return study.h.policy(seed,arm,own,foe,audit)
    player=study.Player(seed,own,foe,audit);proposer,chooser=heads(arm)
    def act(match,view,obs):
        rec=player.menu(match,view,obs,lambda x:accepts(x,proposer))
        k=int(rec["actions"][1]!=rec["actions"][0] and accepts(rec["x"],chooser))
        for key,delta in (("candidate_shortlists",bool(rec["alt"])),("accepted_shortlists",rec["used"]),
                          ("candidate_overrides",rec["actions"][0]!=rec["actions"][1]),("accepted_overrides",k)):
            audit[key]=audit.get(key,0)+int(delta)
        return rec["actions"][k]
    return act


def held():
    rows=data.read(OUT/"held-rollins.json");measured=[]
    for r in rows:
        stats=[]
        for kind in ("first","uniform"):
            gain=np.zeros(4);chosen=[]
            if r["disagreements"]:
                b=study.rollout(r["index"])[kind];q=targets(r["index"],b)
                choices=[(0,0),(1,1),route(b,heads(UNIFORM)),route(b,heads(FIRST))]
                gain=np.array([q[v]-q[0,0] for v in choices]);chosen=[b["actions"][j][k] for j,k in choices]
            stats.append(dict(gain=gain.tolist(),chosen=chosen))
        measured.append(dict(r,stats=stats))
    weights=data.read(league.OUT/"weights.json")["weights"];point=np.zeros((2,4));boots=np.zeros((16000,2,4));rng=np.random.default_rng(92021661)
    for op,w in weights.items():
        x=np.array([[v["gain"] for v in r["stats"]] for r in measured if r["op"]==op])
        point+=w*x.mean(0);boots+=w*x[rng.integers(len(x),size=(len(boots),len(x)))].mean(1)
    result={name:{arm:dict(delta=point[v,j],interval=np.quantile(boots[:,v,j],[.025,.975]).tolist()) for j,arm in enumerate(ARMS)}
            for v,name in enumerate(("first","uniform"))}
    league.write_locked(OUT/"held.json",dict(rows=measured,effects=result))


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("fit","held"))
    a=ap.parse_args();data.init()
    if a.stage=="fit":train()
    else:held()

