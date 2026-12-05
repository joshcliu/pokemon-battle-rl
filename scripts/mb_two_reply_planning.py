"""Test whether the original allied actor benefits from two likely opposing joint replies."""
import argparse
import functools
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_reply_decode as parent
import mb_partner_proposals as evaluation

data,league=parent.data,parent.league
NAME="sketch5-mb-two-reply-planning"
ARM="tworeplyplan"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME


@functools.lru_cache(maxsize=1)
def helper():
    source=parent.helper("modalreply").read_text()
    lib=data.ROOT/"simulator/league_two_joint_replies.cjs"
    original=json.dumps(str(data.ROOT/"simulator/league_reply_decode.cjs"))
    assert source.count(original)==1
    dest=RUN/"public-top-two.cjs";tmp=dest.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(source.replace(original,json.dumps(str(lib))));tmp.replace(dest)
    return dest


@functools.lru_cache(maxsize=1)
def service():
    with patch.object(data,"helper",helper):return data.Service()


def policy(s,own,foe):
    with patch.object(data,"service",service):return data.policy(s,own,foe,parent.ev.gate.fitted(s))


def path(r,j,arm):return RUN/"games"/arm/f"{r['index']}-{j}.json"


@torch.no_grad()
def game(task):
    r,j,arm=task;dest=path(r,j,arm)
    if dest.exists():return
    own,foe,seed,op,seat=(r[k] for k in ("own","foe","seed","op","seat"))
    sim=1903510000+29*r["index"]+j
    actor=policy(seed,own,foe) if arm==ARM else parent.policy(seed,own,foe,"modalreply")
    m=data.Match();league.league_opponent(m,op,own,foe);m.reset(own,foe,sim,seat,preview="native")
    torch.manual_seed(sim+700000000)
    while True:
        done,reward=m.step(actor(m,m.view,data.batch_obs(m.obs())))
        if done:break
    league.v1.save(dest,dict(**r,rep=j,arm=arm,sim=sim,lineup=m.lineup,opp_lineup=m.opponent.lineup,
                             reward=reward,turns=m.battle.turn))


def select(jobs):
    rows=[r for r in data.fixture_bank() if r["validation"]]
    arms=("modalreply",ARM)
    tasks=[(r,j,a) for r in rows for j in (0,1) for a in arms if not path(r,j,a).exists()]
    refs=[Path(__file__),OUT/"protocol.md",helper(),data.ROOT/"simulator/league_two_joint_replies.cjs",
          *[parent.OUT/"versions"/f"modalreply-{s}.json" for s in data.SEEDS]]
    league.write_locked(OUT/"inputs.json",dict(fixtures=rows,files={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs}))
    rng=np.random.default_rng(792084)
    with ProcessPoolExecutor(jobs,mp_context=multiprocessing.get_context("spawn"),initializer=data.init) as pool:
        futures=[pool.submit(game,tasks[i]) for i in rng.permutation(len(tasks))]
        for k,f in enumerate(as_completed(futures),1):
            f.result()
            if k%32==0 or k==len(tasks):print(k,"/",len(tasks),flush=True)
    weights=data.read(league.OUT/"weights.json")["weights"]
    estimate=np.zeros(2);boot=np.zeros(15000);matrix=[]
    for op,w in weights.items():
        matchup=[]
        for r in rows:
            if r["op"]!=op:continue
            vals=[]
            for j in (0,1):
                a,b=[data.read(path(r,j,arm)) for arm in arms]
                assert all(a[k]==b[k] for k in (*r.keys(),"rep","sim","lineup","opp_lineup"))
                v=[(1+a["reward"])/2,(1+b["reward"])/2];vals.append(v)
                matrix.append({k:a[k] for k in (*r.keys(),"rep","sim","lineup","opp_lineup")}|dict(scores=v))
            matchup.append(np.mean(vals,axis=0))
        z=np.array(matchup);estimate+=w*z.mean(0);d=z[:,1]-z[:,0]
        boot+=w*d[rng.integers(len(d),size=(len(boot),len(d)))].mean(1)
    d=estimate[1]-estimate[0];lo,hi=np.quantile(boot,[.025,.975])
    league.write_locked(OUT/"selection.json",dict(control=estimate[0],candidate=estimate[1],delta=d,
                 interval=[lo,hi],selected=bool(d>=.01),fixtures=matrix))
    print(estimate,d,[lo,hi],flush=True)


def version(arm,s):
    refs=[Path(__file__),OUT/"inputs.json",OUT/"selection.json",parent.OUT/"versions"/f"modalreply-{s}.json"]
    path=OUT/"versions"/f"{arm}-{s}.json"
    league.write_locked(path,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    return path


def play(job):
    arm,t=job
    if arm=="parent":return parent.ev.play(job)
    def make(mode,s,own,foe,role,checkpoint=None):
        if role!="candidate":return data.context.ORIGINAL(mode,s,own,foe,role,checkpoint)
        return policy(s,own,foe)
    with patch.object(league,"battle_policy",make):league.play(t)


def screen(jobs):
    with patch.object(evaluation,"OUT",OUT),patch.object(evaluation,"ARM",ARM),patch.object(evaluation,"play",play),patch.object(evaluation,"version",version):
        evaluation.screen(jobs)
    q=data.read(OUT/"selection.json");r=data.read(OUT/"verified.json")
    md=["# Planning our allied pair against two opposing replies","",
        f"On 128 fresh matched games per condition, the modal-reply policy scored {q['control']:.2%} and the top-two policy scored {q['candidate']:.2%}. The weighted comparison was {100*q['delta']:+.2f} points [paired 95% interval {100*q['interval'][0]:+.2f}, {100*q['interval'][1]:+.2f}].",
        "","Both candidates used the same transformer, allies’ eight proposals, eight worlds and three turns. The challenger divided six worlds between the two most likely opposing move pairs in proportion to their public model probabilities. Two worlds continued to use the frozen heuristic."]
    if r["screen"]:md+=["",f"The separate 640-game league score was **{r['screen']['weighted_score']:.2%}**."]
    else:md+=["","The validation result fell below the one-point threshold for entry into the frozen league."]
    if r["confirmation"]:md.append(f"The separate 1,280-game confirmation score was {r['confirmation']['weighted_score']:.2%}.")
    md+=["","[Protocol](protocol.md) · [Exact training-validation rosters, lineups and outcomes](selection.json) · [Verified league result](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("select","screen"));ap.add_argument("--jobs",type=int,default=14)
    args=ap.parse_args();data.init();RUN.mkdir(parents=True,exist_ok=True)
    (select if args.stage=="select" else screen)(args.jobs)

