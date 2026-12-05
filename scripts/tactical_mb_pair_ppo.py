"""Matched terminal continuations for two commands on independent development fixtures."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import functools
import gzip
import json
import multiprocessing
import pickle
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_benchmark_league as league
import mb_expert_iteration as ei
from mb_pair_policy import ARCHIVED_DISTRIBUTION, ARMS, BLOCK, OUT, RUN, TEMPERATURE, load, semantics
from mb_rollout_branches import restore_root
from train_mb_pair_ppo import init
from vgc_posttrain import Match,batch_obs

N_ROOTS = 80
DRAWS = 4

def shortlist(pairs, logits, bias, power):
    scores = logits + bias
    ranked = scores.argsort()[::-1].tolist()
    ids = list(dict.fromkeys([ranked[0],int(logits.argmax()),int(power.argmax()),*ranked]))[:4]
    while len(ids)<min(8,len(ranked)):
        distance=(pairs[:,None,:]!=pairs[ids][None,:,:]).sum(2).min(1)
        diverse=scores+.8*distance
        diverse[ids]=-np.inf
        ids.append(int(diverse.argmax()))
    return ids

def alternatives(view,pairs,scores,index):
    ranked = scores.argsort()[::-1]
    default = pairs[ranked[0]]
    choices = []
    for rank,j in enumerate(ranked[1:32],2):
        other = pairs[j]
        changed = np.flatnonzero(other!=default)
        if len(changed)!=1:continue
        slot=int(changed[0])
        a,b=int(default[slot]),int(other[slot])
        if a>=7 and b>=7 and (a-7)//5==(b-7)//5:
            kind="target"
        else:
            order=ei.text_choice(view,other.tolist()).lower()
            parent=ei.text_choice(view,default.tolist()).lower()
            if not any(word in order+" "+parent for word in
                       ("switch","protect","detect","followme","ragepowder","helpinghand","tailwind","trickroom","fakeout","wideguard")):
                continue
            kind="tactical"
        choices.append((int(j),rank,kind))
    if not choices:return None
    preferred=[r for r in choices if (r[1]>8)==bool(index%2)]
    choices = preferred or choices
    target=[r for r in choices if r[2]==("target" if (index//2)%2 else "tactical")]
    j,rank,kind=(target or choices)[0]
    return [int(ranked[0]),j],rank,kind

class Capture:
    def forecast(self,pos,orders,worlds,depth):
        self.orders=orders
        return []

def root_path(index):
    return RUN/"tactics"/f"{index}.pkl.gz"

@torch.no_grad()
def collect(index):
    path=root_path(index)
    if path.exists():return
    spec=json.loads((league.OUT/"protocol.json").read_text())
    m,i=divmod(index,16)
    seed=2+(i+m)%4
    direction=(i//4+m)%2
    own,foe=spec["team_a"][i],spec["team_b"][(i+5)%16]
    if direction:own,foe=foe,own
    op=league.OPPONENTS[m]
    sim=1_427_500_000+index
    side=("p1","p2")[(i//2+m)%2]
    setup=(own,foe,sim,side)
    model=ei.policy(seed,2)
    _,prior=ei.public_info(own,foe,seed)
    beta=ei.leaf_value(seed,2)
    match=Match()
    league.league_opponent(match,op,own,foe)
    match.reset(*setup,preview="native")
    history=[]
    record=dict(index=index,seed=seed,sim=sim,seat=side,op=op,own=Path(own).stem,foe=Path(foe).stem)
    for t in range(8):
        raw=match.obs()
        obs=batch_obs(raw)
        pairs,logp=ARCHIVED_DISTRIBUTION(model,obs)
        ph=ei.mechanics(match.view,pairs)
        bias=ph@ei.fitted(seed)
        scores=logp.numpy()+bias
        options=alternatives(match.view,pairs.numpy(),scores,index) if len(pairs)>8 and not any(match.view.force_switch) and t>=index%4 else None
        if options:
            capture=Capture()
            with patch.object(ei,"engine",lambda:capture):
                ei.plan(model,obs,match.view,seed,prior,beta)
            if hasattr(capture,"orders"):
                ids,rank,kind=options
                top=shortlist(pairs.numpy(),logp.numpy(),bias,ph[:,0])
                commands=[ei.text_choice(match.view,pairs[j].tolist()).removeprefix("/choose ") for j in top]
                assert capture.orders==commands
                record.update(raw=raw,pairs=pairs.numpy(),bias=bias,power=ph[:,0],
                              semantic=semantics(match.view,pairs),choices=ids,top=top,
                              orders=[ei.text_choice(match.view,pairs[j].tolist()) for j in ids],
                              alt_rank=rank,kind=kind,turn=match.battle.turn,prefix=history.copy())
                break
        action=pairs[int(scores.argmax())].tolist()
        ended,_=match.step(action)
        history.append(action)
        if ended:break
    if "choices" in record:
        terminal=[]
        for j in record["choices"]:
            row=[]
            for draw in range(DRAWS):
                restore_root(match,setup,history,record["raw"])
                rng=torch.Generator().manual_seed(sim+13_000+draw*97_000)
                match.opponent.generator.manual_seed(sim+43_000+draw*97_000)
                ended,r=match.step(record["pairs"][j].tolist())
                while not ended:
                    ps,scores=ei.prior_scores(model,batch_obs(match.obs()),match.view,seed)
                    ix=torch.multinomial(torch.from_numpy(scores/TEMPERATURE).softmax(0),1,generator=rng).item()
                    ended,r=match.step(ps[ix].tolist())
                row.append(r)
            terminal.append(row)
        record["terminal"]=terminal
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    with gzip.open(tmp,"wb",compresslevel=1) as f:pickle.dump(record,f,protocol=5)
    tmp.replace(path)

@functools.lru_cache(maxsize=8)
def frozen(seed,arm,u):
    return load(seed,arm,u).requires_grad_(False)

@torch.no_grad()
def report(steps):
    names=("parent",*ARMS)
    rows=[]
    for i in range(N_ROOTS):
        with gzip.open(root_path(i),"rb") as f:r=pickle.load(f)
        row={k:v for k,v in r.items() if k not in ("raw","pairs","bias","power","semantic","top")}
        if "terminal" in r:
            pairs=torch.from_numpy(r["pairs"])
            means=np.mean(r["terminal"],axis=1)
            row["winner"]=None if means[0]==means[1] else int(means.argmax())
            row["top8"]={};row["greedy"]={}
            for label in names:
                if label=="parent":
                    top=r["top"]
                else:
                    model=frozen(r["seed"],label,steps//BLOCK)
                    ids,lp=ARCHIVED_DISTRIBUTION(model.backbone,batch_obs(r["raw"]))
                    assert torch.equal(ids,pairs)
                    if model.pair is not None:
                        without=shortlist(r["pairs"],lp.numpy(),r["bias"],r["power"])
                        bias=torch.tensor(r["bias"],dtype=lp.dtype)
                        prior=(lp+bias).softmax(0)[None]
                        sem=torch.from_numpy(r["semantic"]).long()[None]
                        residual=model.pair(prior,pairs[None],sem)[0]
                        row["pair_bonus_span"]=float(residual.max()-residual.min())
                        lp=lp+residual
                    top=shortlist(r["pairs"],lp.numpy(),r["bias"],r["power"])
                    if model.pair is not None:
                        row["head_changed_greedy"]=top[0]!=without[0]
                        row["head_changed_shortlist"]=set(top)!=set(without)
                row["top8"][label]=[j in top for j in r["choices"]]
                row["greedy"][label]=[j==top[0] for j in r["choices"]]
        rows.append(row)
    labeled=[r for r in rows if r.get("winner") is not None]
    alternative=[r for r in labeled if r["winner"]==1]
    def hits(group,metric):
        return {n:sum(r[metric][n][r["winner"]] for r in group) for n in names}
    result=dict(steps=steps,scheduled=N_ROOTS,eligible=sum("terminal" in r for r in rows),draws=DRAWS,
                strict=len(labeled),top8_hits=hits(labeled,"top8"),greedy_hits=hits(labeled,"greedy"),
                alternative_winners=len(alternative),alternative_top8=hits(alternative,"top8"),rows=rows)
    league.v1.save(OUT/f"tactics-{steps}.json",result)
    print({k:v for k,v in result.items() if k!="rows"},flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs",default=12,type=int)
    ap.add_argument("--report",type=int,choices=(16384,65536))
    args=ap.parse_args()
    init()
    if args.report:report(args.report)
    else:
        with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=init) as pool:
            for i,_ in enumerate(pool.map(collect,range(N_ROOTS)),1):
                if i%10==0:print(i,"/",N_ROOTS,flush=True)

