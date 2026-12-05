"""Fit a terminal-return correction to the choice among a frozen searcher's joint commands."""
import argparse
import functools
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_benchmark_league as league
import mb_command_coverage as coverage
import mb_expert_iteration as expert
import mb_paired_improvement_bank as initial
import measure_mb_continuation_credit as probe
import measure_mb_shortlist_credit as audit
from train_mb_pair_ppo import init
from vgc_posttrain import Match,batch_obs

NAME="sketch5-mb-joint-search-value"
OUT=league.ROOT/"results"/NAME
RUN=league.ROOT/"runs"/NAME
ARM="jointsearchvalue"
ORIGINAL=league.battle_policy
PLAN=league.plan
BACKUP=expert.backed_up_values
SCALES=(0,.25,.5,1,2)


def read(path):
    return json.loads(path.read_text())


def checkpoint(seed):
    return OUT/f"fit-{seed}.json"


def capture(model,obs,view,seed,prior,beta):
    payload={}
    def capture_values(worlds,coeff,depth):
        # Aggregate the original leaf values once for each world. The mean reconstructs the deployed search exactly.
        per_world=np.asarray([BACKUP([w],coeff,depth) for w in worlds])
        payload["worlds"]=per_world
        return per_world.mean(0)
    with patch.object(expert,"backed_up_values",capture_values):
        result=PLAN(model,obs,view,seed,prior,beta)
    if result["ids"] is None:return result,None
    chosen=result["ids"]
    trajectories=payload["worlds"]
    mean=trajectories.mean(0)
    low,high=np.quantile(trajectories,[.25,.75],axis=0)
    advantage=trajectories-trajectories.mean(1,keepdims=True)
    per_world=trajectories@np.array(expert.CONFIGS[expert.MODE][2])
    on_top=np.isclose(per_world,per_world.max(1,keepdims=True)).mean(0)
    phi=expert.mechanics(view,result["pairs"])[chosen]
    base=result["values"]+result["gap"]
    x=np.column_stack((phi,mean,trajectories.std(0),low,high,advantage.min(0),advantage.max(0),
                       result["gap"],on_top))
    assert np.isfinite(x).all()
    return result,dict(features=x,base=base,actions=result["pairs"][chosen].tolist())


def predicted(record,params):
    design=np.asarray(record["features"])
    design=(design-design.mean(0))/np.asarray(params["stdev"])
    return np.clip(design@np.asarray(params["beta"]),-.5,.5)


@functools.lru_cache(maxsize=4)
def trained(seed):
    return read(checkpoint(seed)),read(OUT/"selection.json")["scale"]


def policy(seed,own,foe,mode):
    ordinary=ORIGINAL(mode,seed,own,foe,"candidate")
    if mode=="actor":return ordinary
    parameters,scale=trained(seed)
    def act(match,view,obs):
        def plan(model,raw,board,s,prior,beta):
            result,record=capture(model,raw,board,s,prior,beta)
            if record is None:return result
            index=int((record["base"]+scale*predicted(record,parameters)).argmax())
            return {**result,"action":record["actions"][index]}
        with patch.object(league,"plan",plan):return ordinary(match,view,obs)
    return act


def cases():
    fixtures=[]
    for source,rows in (("initial",read(initial.OUT/"data.json")["fixtures"]),
                        ("coverage",read(coverage.OUT/"data.json")["matrix"])):
        for r in rows:
            i,j=r["spec"] if "spec" in r else (r["index"],r["root"])
            tag=("val48" if source=="initial" else "val40") if r["validation"] else "fit"
            fixtures.append((i,j,tag,source))
    for i,j in read(probe.OUT/"inputs.json")["cases"]:
        fixtures.append((i,j,"diagnostic","audit"))
    assert len(set(i for i,j,tag,source in fixtures))==len(fixtures)==512
    return fixtures


@torch.no_grad()
def collect(job):
    i,j,tag,src=job
    dest=RUN/"rows-v2"/f"{i}.json"
    if dest.exists():return
    g=probe.read(i)
    root=g["rows"][j]
    own,foe,seat,op,seed,sim,valid=probe.data.fixture(i)
    # Building either public prior can reset the shared simulator to team preview.
    play=ORIGINAL("heuristic",seed,own,foe,"candidate")
    m=Match()
    league.league_opponent(m,op,own,foe)
    m.reset(own,foe,sim,seat,preview="native")
    model=expert.policy(seed,2)
    rng=torch.Generator().manual_seed(sim+1020)
    for _ in range(root["request"]):
        p,v=expert.prior_scores(model,batch_obs(m.obs()),m.view,seed)
        ix=torch.multinomial(torch.from_numpy(v/1.5).softmax(0),1,generator=rng).item()
        assert not m.step(p[ix].tolist())[0]
    np.testing.assert_array_equal(m.obs()["observation"],root["obs"])
    data={}
    def observe(*args):
        result,features=capture(*args)
        if features is not None:data.update(features)
        return result
    with patch.object(league,"plan",observe):actual=play(m,m.view,batch_obs(m.obs()))
    np.testing.assert_array_equal(m.obs()["observation"],root["obs"])
    result={k:g[k] for k in ("own","foe","seat","op","sim","seed","validation")}
    result.update(id=i,root=j,panel=tag,actual=list(actual),turn=root["turn"],lineups=[m.lineup,m.opponent.lineup])
    if data:
        assert data["actions"][int(data["base"].argmax())]==list(actual)
        result.update(features=data["features"].tolist(),base=data["base"].tolist(),actions=data["actions"])
        if src!="audit":
            folder=initial.RUN if src=="initial" else coverage.RUN
            saved=read(folder/"branches"/f"{i}-{j}.json")
            assert (saved["sim"],saved["own"],saved["foe"])==(sim,g["own"],g["foe"])
            original=root["actions"].tolist()
            included=[(n,data["actions"].index(a)) for n,a in enumerate(original) if a in data["actions"]]
            result["measured"]=[k for n,k in included]
            result["outcomes"]=np.asarray(saved["deployed"])[:,[n for n,k in included]].mean(0).tolist()
    league.v1.save(dest,result)


def load_rows():
    return [read(RUN/"rows-v2"/f"{i}.json") for i,*_ in cases()]


def fitting(train,seed,weights):
    rng=np.random.default_rng(610784+seed)
    xs=[];ys=[];ws=[]
    for op,weight in weights.items():
        fixtures=[r for r in train if r["op"]==op]
        for i in rng.choice(len(fixtures),size=len(fixtures)):
            r=fixtures[i]
            ix=r["measured"]
            x=np.asarray(r["features"])[ix]
            y=r["outcomes"]-np.asarray(r["base"])[ix]
            xs.extend(x-x.mean(0))
            ys.extend(y-y.mean())
            ws.extend([weight/len(fixtures)/len(ix)]*len(ix))
    x,y,w=map(np.asarray,(xs,ys,ws))
    stdev=np.sqrt(np.maximum(np.sum(w[:,None]*x*x,axis=0),.0025))
    normalized=x/stdev
    lhs=(normalized.T*w)@normalized+.15*np.eye(len(stdev))
    beta=np.linalg.solve(lhs,normalized.T@(w*y))
    return dict(seed=seed,beta=beta.tolist(),stdev=stdev.tolist(),positions=len(train))


def panel_metrics(rows,models,scale,weights,full=False):
    # A no-search board or a measured singleton contributes a paired zero on the original panel denominator.
    by_op={op:[] for op in weights}
    detail=[]
    for r in rows:
        if full:
            a=read(audit.RUN/"rows"/f"{r['id']}.json")
            assert (a["sim"],a["actions"][0])==(r["sim"],r["actual"])
        new=[];delta=[]
        if "base" in r:
            eligible=np.arange(len(r["base"])) if full else np.array(r["measured"],int)
            if full:
                assert set(map(tuple,r["actions"]))==set(map(tuple,a["actions"][:a["shortlist_size"]]))
                y=np.array([np.mean(a["terminal"][a["actions"].index(p)]) for p in r["actions"]])
            else:y=np.array(r["outcomes"])
            if len(eligible)>=2:
                base=np.array(r["base"])[eligible]
                reference=int(base.argmax())
                for seed,params in models.items():
                    picked=int((base+scale*predicted(r,params)[eligible]).argmax())
                    new.append(bool(picked!=reference))
                    delta.append(float(y[picked]-y[reference]))
        if not new:new=[False]*len(models);delta=[0.]*len(models)
        by_op[r["op"]].append(float(np.mean(delta)))
        detail.append(dict(id=r["id"],sim=r["sim"],matched_differences=delta,changes=new))
    rng=np.random.default_rng(520009)
    mean=0.;boot=np.zeros(20000)
    for op,w in weights.items():
        z=by_op[op]
        mean+=w*np.mean(z)
        boot+=w*rng.choice(z,size=(len(boot),len(z))).mean(1)
    return dict(positions=len(rows),score_change=float(mean),paired_95=np.quantile(boot,[.025,.975]).tolist(),
                changed_per_model=float(sum(np.mean(r["changes"]) for r in detail)),rows=detail)


def fit():
    rows=load_rows()
    fit_rosters={r[k] for r in rows if r["panel"]=="fit" for k in ("own","foe")}
    valid_rosters={r[k] for r in rows if r["panel"] in ("val48","val40") for k in ("own","foe")}
    assert fit_rosters.isdisjoint(valid_rosters)
    weights=read(league.OUT/"weights.json")["weights"]
    training=[r for r in rows if r["panel"]=="fit" and len(r.get("measured",[]))>=2]
    models={s:fitting(training,s,weights) for s in league.SEEDS}
    for s,params in models.items():league.write_locked(checkpoint(s),params)
    tune={k:panel_metrics([r for r in rows if r["panel"]=="val48"],models,k,weights) for k in SCALES}
    scale=max(SCALES,key=lambda k:tune[k]["score_change"])
    holdout=panel_metrics([r for r in rows if r["panel"]=="val40"],models,scale,weights)
    league.write_locked(OUT/"selection.json",dict(scale=scale,validation={k:r["score_change"] for k,r in tune.items()}))
    counts={tag:sum(r["panel"]==tag and len(r.get("measured",[]))>=2 for r in rows) for tag in ("fit","val48","val40")}
    league.v1.save(OUT/"fit.json",dict(usable=counts,clamp=.5,scale=scale,fit_rosters=len(fit_rosters),
        validation_rosters=len(valid_rosters),tune=tune[scale],validation=holdout,
        fixtures=[{k:r[k] for k in ("id","root","sim","seed","own","foe","seat","op","panel","lineups")} for r in rows]))
    print("usable",counts,"scale",scale,"validation gain",holdout["score_change"],flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("collect","fit","audit","smoke"))
    ap.add_argument("--jobs",type=int,default=10)
    args=ap.parse_args()
    init()
    if args.stage=="fit":return fit()
    if args.stage=="audit":
        rows=[r for r in load_rows() if r["panel"]=="diagnostic"]
        weights=read(league.OUT/"weights.json")["weights"]
        m={s:read(checkpoint(s)) for s in league.SEEDS}
        result=panel_metrics(rows,m,read(OUT/"selection.json")["scale"],weights,full=True)
        league.v1.save(OUT/"diagnostic.json",result)
        print(result["score_change"],result["paired_95"],flush=True)
        return
    jobs=cases()
    sources=(Path(__file__),OUT/"protocol.md",probe.OUT/"inputs.json",initial.OUT/"data.json",coverage.OUT/"data.json",league.OUT/"protocol.json")
    league.write_locked(OUT/"inputs-v2.json",dict(fixtures=jobs,hashes={str(p.relative_to(league.ROOT)):league.v1.filehash(p) for p in sources}))
    if args.stage=="smoke":
        collect(jobs[0])
        return
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=init) as pool:
        for k,_ in enumerate(pool.map(collect,jobs),1):
            if k%64==0:print(k,"/",len(jobs),flush=True)


if __name__=="__main__":main()

