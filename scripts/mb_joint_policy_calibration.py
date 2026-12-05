"""Episodic policy search for the strengths of the two interacting battle models."""
import argparse
import functools
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import eval_mb_joint_response as reference

ev=reference.ev
data=ev.data
league=data.league
OUT=data.ROOT/"results/sketch5-mb-joint-policy-calibration"
RUN=data.ROOT/"runs/sketch5-mb-joint-policy-calibration"
ARM="jointcalibration"
ORIGINAL_BELIEFS=data.context.ei.public_beliefs
ORIGINAL_HELPER=data.helper
INITIAL=((1.,1.),(.25,1.),(2.,1.),(1.,0.),(1.,2.),(.25,2.),(2.,0.),(2.,2.))


def helper():
    src=ORIGINAL_HELPER().read_text()
    line="const logit=replyFeatures.adjusted(b,side,i,o,token,belief);"
    assert src.count(line)==1
    new="""const predicted=replyFeatures.adjusted(b,side,i,o,token,belief);
      const old=belief.logits[i][token];
      const logit=belief.replyStrength===1?predicted:
          (belief.replyStrength===0?old:old+belief.replyStrength*(predicted-old));"""
    dest=RUN/"calibrated-helper.cjs";tmp=dest.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(src.replace(line,new));tmp.replace(dest)
    return dest


@functools.lru_cache(maxsize=1)
def service():
    with patch.object(data,"helper",helper):return data.Service()


def policy(seed,own,foe,params):
    own_strength,reply_strength=params
    with patch.object(data,"service",service):actor=data.policy(seed,own,foe,ev.gate.fitted(seed))
    def beliefs(*args):
        records=ORIGINAL_BELIEFS(*args)
        for r in records:r["replyStrength"]=reply_strength
        return records
    def act(m,v,raw):
        with patch.object(data.context,"BETA",8*own_strength),patch.object(data.context.ei,"public_beliefs",beliefs):
            return actor(m,v,raw)
    return act


def path(g,k,r,j):return RUN/"games"/str(g)/f"{k}-{r['index']}-{j}.json"


@torch.no_grad()
def game(task):
    g,k,param,r,j=task
    dest=path(g,k,r,j)
    if dest.exists():return
    seed,own,foe,seat,op=(r[h] for h in ("seed","own","foe","seat","op"))
    sim=1_504_900_000+g*10_000+23*r["index"]+j
    act=policy(seed,own,foe,param)
    m=data.Match();league.league_opponent(m,op,own,foe)
    m.reset(own,foe,sim,seat,preview="native");torch.manual_seed(sim+700_000_000)
    while True:
        done,reward=m.step(act(m,m.view,data.batch_obs(m.obs())))
        if done:break
    league.v1.save(dest,dict(**r,generation=g,candidate=k,strengths=param,sim=sim,rep=j,win=(1+reward)/2,
                            lineup=m.lineup,opp_lineup=m.opponent.lineup))


def fixtures():
    training=[r for r in data.fixture_bank() if not r["validation"]]
    rng=np.random.default_rng(792692)
    groups=[[] for _ in range(3)]
    for op,n in zip(league.OPPONENTS,(4,4,4,10,10),strict=True):
        rows=[r for r in training if r["op"]==op]
        picked=rng.permutation(len(rows))[:3*n]
        for j in range(3):groups[j].extend(rows[int(i)] for i in picked[j*n:(j+1)*n])
    assert all({r["seed"] for r in g}==set(data.SEEDS) for g in groups)
    return groups


def candidates(g,history):
    if g==0:return [list(x) for x in INITIAL]
    last=history[-1]
    elite=np.asarray([last["settings"][i] for i in np.argsort(-np.array(last["weighted"]),kind="stable")[:3]])
    center=.75*elite.mean(0)+.25*np.asarray(last["center"])
    spread=np.maximum(elite.std(0),[.27,.27])*(1 if g==1 else .75)
    rng=np.random.default_rng(953042+g)
    out=[[1.,1.]]
    def add(v):
        cand=np.round(np.clip(v,0,2.5),3).tolist()
        if cand not in out:out.append(cand)
    add(elite[0]);add(center)
    while len(out)<8:add(rng.normal(center,spread))
    return out


def evaluate(pool,g,settings,group,reps):
    tasks=[(g,k,p,r,j) for k,p in enumerate(settings) for r in group for j in range(reps) if not path(g,k,r,j).exists()]
    rng=np.random.default_rng(916300+g)
    for i,_ in enumerate(pool.map(game,[tasks[i] for i in rng.permutation(len(tasks))]),1):
        if i%64==0 or i==len(tasks):print("generation",g,i,"/",len(tasks),flush=True)
    weights=data.read(league.OUT/"weights.json")["weights"];point=np.zeros(len(settings));boot=np.zeros((20000,len(settings)))
    rows=[];per={}
    for op,w in weights.items():
        ps=[]
        for r in group:
            if r["op"]!=op:continue
            draws=[]
            for j in range(reps):
                recs=[data.read(path(g,k,r,j)) for k in range(len(settings))]
                assert all(v["strengths"]==settings[k] and (v["sim"],v["lineup"],v["opp_lineup"])==(recs[0]["sim"],recs[0]["lineup"],recs[0]["opp_lineup"]) for k,v in enumerate(recs))
                wins=[p["win"] for p in recs];draws.append(wins)
                rows.append(dict(**r,sim=recs[0]["sim"],rep=j,lineup=recs[0]["lineup"],opp_lineup=recs[0]["opp_lineup"],scores=wins))
            ps.append(np.mean(draws,0))
        x=np.asarray(ps);point+=w*x.mean(0);per[op]=x.mean(0).tolist()
        boot+=w*x[rng.integers(0,len(ps),(len(boot),len(ps)))].mean(1)
    return dict(settings=settings,weighted=point.tolist(),by_opponent=per,fixtures=rows),boot


@torch.no_grad()
def smoke():
    fixtures0=[next(r for r in data.fixture_bank() if r["seat"]==side and r["validation"]) for side in ("p1","p2")]
    checks=[]
    for r in fixtures0:
        old=data.load_gzip(data.filename(r,0))
        seed,own,foe,seat,op,sim=(old[k] for k in ("seed","own","foe","seat","op","sim"))
        for strength,expected in (([1,1],data.policy(seed,own,foe,ev.gate.fitted(seed))),([1,0],data.context.policy(seed,own,foe,"heuristic"))):
            actors=[expected,policy(seed,own,foe,strength)]
            m=data.Match();league.league_opponent(m,op,own,foe)
            m.reset(own,foe,sim,seat,preview="native");torch.manual_seed(sim+700000000)
            decisions=0
            while True:
                raw=data.batch_obs(m.obs());a,b=[p(m,m.view,raw) for p in actors]
                assert a==b,(r["index"],strength,decisions,a,b)
                done,reward=m.step(a);decisions+=1
                if done:break
            checks.append(dict(index=r["index"],seat=seat,strength=strength,decisions=decisions,reward=reward))
    league.v1.save(OUT/"parity.json",checks);print(checks,flush=True)


def train(jobs):
    groups=fixtures();validation=[r for r in data.fixture_bank() if r["validation"]]
    refs=(Path(__file__),OUT/"protocol.md",helper(),OUT/"parity.json",data.OUT/"data.json",
          *[ev.train.checkpoint(s) for s in data.SEEDS])
    league.write_locked(OUT/"inputs.json",dict(files={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs},
                                              fitting=groups,validation=validation))
    history=[]
    with ProcessPoolExecutor(jobs,mp_context=multiprocessing.get_context("spawn"),initializer=data.init) as pool:
        for g,group in enumerate(groups):
            params=candidates(g,history)
            league.write_locked(OUT/f"settings-{g}.json",params)
            row,_=evaluate(pool,g,params,group,1)
            elite=np.argsort(-np.asarray(row["weighted"]),kind="stable")[:3]
            row["center"]=(np.asarray(params)[elite].mean(0)*.75+.25*np.asarray(history[-1]["center"] if history else [1,1])).tolist()
            history.append(row)
            league.v1.save(OUT/f"generation-{g}.json",row);print("elite",g,params[int(elite[0])],row["weighted"][int(elite[0])],flush=True)
        winner=history[-1]["settings"][int(np.argmax(history[-1]["weighted"]))]
        combos=[[1.,1.],[winner[0],1.],[1.,winner[1]],winner]
        row,boot=evaluate(pool,3,combos,validation,2)
    v=np.asarray(row["weighted"]);linear=np.asarray([[-1,1,0,0],[-1,0,1,0],[-1,0,0,1],[1,-1,-1,1]])
    values=v@linear.T;samples=boot@linear.T
    row["contrasts"]={key:dict(delta=values[i],paired_95=np.quantile(samples[:,i],[.025,.975]).tolist())
                      for i,key in enumerate(("allied_only","opposing_only","both","interaction"))}
    row["promoted"]=bool(values[2]>=.01);league.write_locked(OUT/"factorial.json",row)
    print("factorial",v.tolist(),row["contrasts"],row["promoted"],flush=True)


def version(arm,seed):
    refs=[Path(__file__),OUT/"protocol.md",OUT/"inputs.json",OUT/"factorial.json",data.OUT/"versions"/f"learnedreply-{seed}.json"]
    dest=OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(dest,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    return dest


def play(job):
    arm,task=job
    if arm=="parent":return ev.play(job)
    params=data.read(OUT/"factorial.json")["settings"][-1]
    def factory(kind,s,own,foe,role,checkpoint=None):
        if role!="candidate":return data.context.ORIGINAL(kind,s,own,foe,role,checkpoint)
        return policy(s,own,foe,params)
    with patch.object(league,"battle_policy",factory):league.play(task)


def screen(jobs):
    selection=data.read(OUT/"factorial.json");r=None;confirm=None
    if selection["promoted"]:
        def run(arm,panel):
            with patch.object(reference,"pair",SimpleNamespace(OUT=OUT)),patch.object(reference,"play",play),patch.object(reference,"version",version):
                reference.run(arm,panel,jobs)
        run(ARM,"screen")
        r=ev.evaluation.verify(ARM,"screen",640)
        r["against_mechanics"]=ev.evaluation.compare(ev.evaluation.label("learnedreply"),ev.evaluation.label(ARM),"screen",list(data.SEEDS))
        if r["weighted_score"]>=.70:
            run(ARM,"full");run("parent","full")
            with patch.dict(league.PANELS,{"confirmation":(5,9)}):confirm=ev.evaluation.verify(ARM,"confirmation",1280)
    league.v1.save(OUT/"verified.json",dict(screen=r,confirmation=confirm))
    if r:print(r["weighted_score"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("smoke","train","screen"));ap.add_argument("--jobs",type=int,default=20)
    args=ap.parse_args();data.init();RUN.mkdir(parents=True,exist_ok=True)
    if args.stage=="smoke":smoke()
    elif args.stage=="train":train(args.jobs)
    else:screen(args.jobs)

