"""Test a learned policy for the opponent's two later simulated turns."""
import argparse
import functools
import json
import multiprocessing
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import mb_reply_decode as root
import train_mb_joint_continuations as train

data=train.data
league=data.league
ev=root.ev
reference=root.reference
OUT=train.OUT;RUN=train.RUN
ARMS=("heuristicsample","heuristicmodal","learnedlatersample","learnedlatermodal")


@functools.lru_cache(maxsize=16)
def helper(arm,s):
    src=root.helper("modalreply").read_text()
    old='!chooseModeledMove(b,side,key+"-"+phase+side.id,side === b.p1 ? 0.10 : 0.20)'
    assert src.count(old)==1
    model=data.read(OUT/f"model-{s}.json") if arm.startswith("learned") else None
    lib=json.dumps(str(data.ROOT/"simulator/league_rollout_pair.cjs"))
    code='!(side===b.p1?chooseModeledMove(b,side,key+"-"+phase+side.id,.10):later.choose(b,side,key+"-"+phase+side.id,options,uniform,laterModel,'+json.dumps(arm.endswith("modal"))+'))'
    src='const later=require('+lib+');\nconst laterModel='+json.dumps(model)+';\n'+src.replace(old,code)
    dst=RUN/f"{arm}-{s}.cjs";tmp=dst.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(src);tmp.replace(dst)
    return dst


_services={}
def engine(arm,s):
    key=(arm,s)
    if key in _services:return _services[key]
    for v in _services.values():v.close()
    _services.clear();path=helper(arm,s)
    with patch.object(data,"helper",lambda:path):_services[key]=data.Service()
    return _services[key]


def policy(s,own,foe,arm,exercise_control=False):
    if arm=="heuristicsample" and not exercise_control:return root.policy(s,own,foe,"modalreply")
    with patch.object(data,"service",lambda:engine(arm,s)):
        return data.policy(s,own,foe,ev.gate.fitted(s))


@torch.no_grad()
def parity():
    fixtures=data.fixture_bank();res=[]
    for side in ("p1","p2"):
        r=next(f for f in fixtures if f["validation"] and f["seat"]==side)
        archive=data.read(root.trial_path("modalreply",r,0))
        seed,own,foe,op,sim=(archive[k] for k in ("seed","own","foe","op","sim"))
        a=policy(seed,own,foe,"heuristicsample");b=policy(seed,own,foe,"heuristicsample",True)
        m=data.Match();league.league_opponent(m,op,own,foe)
        m.reset(own,foe,sim,side,preview="native");torch.manual_seed(sim+700000000)
        decisions=0
        while True:
            obs=data.batch_obs(m.obs());y=a(m,m.view,obs);z=b(m,m.view,obs)
            assert y==z;done,reward=m.step(y);decisions+=1
            if done:break
        assert (reward,m.battle.turn,m.lineup,m.opponent.lineup)==(archive["reward"],archive["turns"],archive["lineup"],archive["opp_lineup"])
        row=data.load_gzip(data.filename(r,0))["rows"][0]
        x=row["features"][row["ids"]>=0].astype(np.float32)
        model=data.read(OUT/f"model-{seed}.json");net=train.Scorer(x.shape[1])
        for layer,k in ((net.h,"hidden"),(net.out,"out")):layer.load_state_dict({name:torch.tensor(w) for name,w in model[k].items()})
        expected=net(torch.tensor(x))[0].numpy()
        js="const f=require('node:fs'),h=require(process.argv[1]);const [x,p]=JSON.parse(f.readFileSync(0,'utf8'));process.stdout.write(JSON.stringify(x.map(v=>h.scoreVec(v,p))));"
        pr=subprocess.run([data.node_binary(),"-e",js,str(data.ROOT/"simulator/league_rollout_pair.cjs")],input=json.dumps([x.tolist(),model]),text=True,capture_output=True,check=True)
        np.testing.assert_allclose(expected,json.loads(pr.stdout),atol=3e-6,rtol=1e-5)
        res.append(dict(seat=side,decisions=decisions,options=len(x),team=own,foe=foe))
    league.v1.save(OUT/"parity.json",res);print(res,flush=True)


def path(arm,r,j):return RUN/"games"/arm/f"{r['index']}-{j}.json"


@torch.no_grad()
def trial(job):
    r,rep,arm=job;dest=path(arm,r,rep)
    if dest.exists():return
    seed,own,foe,seat,op=(r[k] for k in ("seed","own","foe","seat","op"))
    sim=1_416_381_000+23*r["index"]+rep
    a=policy(seed,own,foe,arm)
    m=data.Match();league.league_opponent(m,op,own,foe)
    m.reset(own,foe,sim,seat,preview="native");torch.manual_seed(sim+700000000)
    while True:
        done,reward=m.step(a(m,m.view,data.batch_obs(m.obs())))
        if done:break
    league.v1.save(dest,dict(**r,arm=arm,rep=rep,sim=sim,win=(1+reward)/2,turns=m.battle.turn,lineup=m.lineup,opp_lineup=m.opponent.lineup))


def select(jobs):
    p=data.read(OUT/"prediction.json")
    refs=[Path(__file__),Path(train.__file__),data.ROOT/"simulator/league_rollout_pair.cjs",OUT/"protocol.md",OUT/"parity.json",
          *[OUT/f"model-{s}.json" for s in data.SEEDS],*[root.OUT/"versions"/f"modalreply-{s}.json" for s in data.SEEDS]]
    league.write_locked(OUT/"factorial-inputs.json",{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    if not p["proceed"]:
        league.v1.save(OUT/"selection.json",dict(selected=None,reason="prediction threshold"));return
    fixtures=[r for r in data.fixture_bank() if r["validation"]]
    tasks=[(r,j,a) for a in ARMS for s in data.SEEDS for r in fixtures if r["seed"]==s for j in range(2) if not path(a,r,j).exists()]
    # Keeping nearby tasks on the same model and seed reuses the already loaded Node runtime.
    with ProcessPoolExecutor(jobs,mp_context=multiprocessing.get_context("spawn"),initializer=data.init) as pool:
        for n,_ in enumerate(pool.map(trial,tasks),1):
            if n%64==0 or n==len(tasks):print(n,"/",len(tasks),flush=True)
    weights=data.read(league.OUT/"weights.json")["weights"];point=np.zeros(4);boot=np.zeros((20000,4))
    matrix=[];by={};rng=np.random.default_rng(618132)
    for op,w in weights.items():
        xs=[]
        for r in fixtures:
            if r["op"]!=op:continue
            draws=[]
            for j in range(2):
                recs=[data.read(path(a,r,j)) for a in ARMS]
                assert all((v["sim"],v["lineup"],v["opp_lineup"])==(recs[0]["sim"],recs[0]["lineup"],recs[0]["opp_lineup"]) for v in recs)
                wins=[v["win"] for v in recs];draws.append(wins)
                matrix.append(dict(**r,rep=j,sim=recs[0]["sim"],lineup=recs[0]["lineup"],opp_lineup=recs[0]["opp_lineup"],wins=dict(zip(ARMS,wins))))
            xs.append(np.mean(draws,0))
        x=np.asarray(xs);by[op]=x.mean(0).tolist();point+=w*x.mean(0);boot+=w*x[rng.integers(0,len(xs),(len(boot),len(xs)))].mean(1)
    idx=1+int(np.argmax(point[1:]))
    best=ARMS[idx] if point[idx]-point[0]>=.01 else None
    contrasts=np.array([[-1,1,0,0],[-1,0,1,0],[-1,0,0,1],[1,-1,-1,1]])
    labels=("mode_only","learned_only","both","interaction")
    out=dict(selected=best,scores=dict(zip(ARMS,point.tolist())),fixtures=matrix,by_opponent=by,
        contrasts={label:dict(delta=float(point@v),interval=np.quantile(boot@v,[.025,.975]).tolist()) for label,v in zip(labels,contrasts)})
    league.write_locked(OUT/"selection.json",out)
    print(out["scores"],best,flush=True)


def version(arm,s):
    refs=[Path(__file__),OUT/"factorial-inputs.json",OUT/"selection.json",OUT/f"model-{s}.json",helper(arm,s)]
    dest=OUT/"versions"/f"{arm}-{s}.json"
    league.write_locked(dest,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    return dest


def play(job):
    arm,task=job
    if arm=="parent":return ev.play(job)
    def factory(kind,seed,own,foe,role,checkpoint=None):
        if role!="candidate":return data.context.ORIGINAL(kind,seed,own,foe,role,checkpoint)
        return policy(seed,own,foe,arm)
    with patch.object(league,"battle_policy",factory):league.play(task)


def screen(jobs):
    selected=data.read(OUT/"selection.json")["selected"];r=None;confirm=None
    if selected:
        def run(arm,panel):
            with patch.object(reference,"pair",SimpleNamespace(OUT=OUT)),patch.object(reference,"play",play),patch.object(reference,"version",version):
                reference.run(arm,panel,jobs)
        run(selected,"screen");r=ev.evaluation.verify(selected,"screen",640)
        r["against_modal"]=ev.evaluation.compare(ev.evaluation.label("modalreply"),ev.evaluation.label(selected),"screen",list(data.SEEDS))
        if r["weighted_score"]>=.7:
            run(selected,"full");run("parent","full")
            with patch.dict(league.PANELS,{"confirmation":(5,9)}):confirm=ev.evaluation.verify(selected,"confirmation",1280)
    league.v1.save(OUT/"verified.json",dict(selected=selected,screen=r,confirmation=confirm))
    if r:print(selected,r["weighted_score"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("parity","select","screen"));ap.add_argument("--jobs",type=int,default=32)
    args=ap.parse_args();data.init();RUN.mkdir(parents=True,exist_ok=True)
    if args.stage=="parity":parity()
    elif args.stage=="select":select(args.jobs)
    else:screen(args.jobs)

