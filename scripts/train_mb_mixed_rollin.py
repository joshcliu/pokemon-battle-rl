"""Fit identical conservative joint-action critics to two matched state distributions."""
import argparse
import functools
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import mb_mixed_rollin as study

data,league=study.data,study.league
cross=study.cross
ARMS=("incumbentrollin","mixedrollin")
NAMES=("Incumbent positions","Half incumbent, half challenger positions")
RIDGE=.8
BOUND=.10


def design(b,seed):
    slot,partner=study.challenger.value.design(b["embeddings"][seed],b["orders"],b["scores"])
    x=np.column_stack((slot,partner,b["world_features"]))
    assert len(x)==4 and np.isfinite(x).all()
    return x-x[0]


def dataset(table,arm,seed):
    groups={}
    for r in table:
        i,j=r["index"],r["rep"]
        route="incumbent" if arm==ARMS[0] else r["actual"]
        root=study.root(i,j);b=root["boards"][route]
        y=[]
        for d in range(study.DRAWS):
            rec=data.read(study.end_path(i,j,route,d))
            assert (rec["index"],rec["rep"],rec["route"],rec["draw"],rec["digest"],rec["orders"])==(i,j,route,d,b["digest"],b["orders"])
            y.append(rec["scores"])
        y=np.asarray(y);assert y.shape==(study.DRAWS,4) and np.isin(y,[0.,.5,1.]).all()
        scores=np.asarray(b["scores"]);gap=scores-scores[0]
        target=y.mean(0)-y[:,0].mean()-gap
        groups.setdefault(r["op"],{}).setdefault(i,[]).append((design(b,seed)[1:],target[1:]))
    return groups


def fit_one(groups,seed):
    rng=np.random.default_rng(79205200+seed)
    weights=data.read(league.OUT/"weights.json")["weights"]
    ensemble=[]
    for k in range(4):
        xs=[];ys=[];ws=[]
        for op,w in weights.items():
            group=groups[op];idx=sorted(group)
            for i in rng.choice(idx,len(idx),replace=True):
                assert len(group[i])==2
                for x,y in group[i]:
                    xs.extend(x);ys.extend(y);ws.extend([w/(6*len(idx))]*3)
        x=np.asarray(xs);y=np.asarray(ys);ws=np.asarray(ws)
        assert np.isclose(ws.sum(),1.)
        scale=np.sqrt(ws@(x*x)).clip(.025)
        z=x/scale
        coef=np.linalg.solve((z.T*ws)@z+RIDGE*np.eye(z.shape[1]),z.T@(ws*y))
        ensemble.append((coef/scale).tolist())
    return dict(ensemble=ensemble,bound=BOUND,seed=seed,ridge=RIDGE)


def fit():
    matrix=data.read(study.OUT/"matrix.json")["slots"]
    refs=[Path(__file__),study.OUT/"inputs.json",study.OUT/"matrix.json"]
    league.write_locked(study.OUT/"fit-inputs.json",{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    for s in data.SEEDS:
        for arm in ARMS:
            model=fit_one(dataset(matrix,arm,s),s)
            league.write_locked(study.OUT/f"{arm}-{s}.json",model)
    print("fitted",2*len(data.SEEDS),"deployment models",len(matrix)*4*study.DRAWS,"terminal labels per arm",flush=True)


@functools.lru_cache(maxsize=8)
def model_for(arm,seed):
    p=data.read(study.OUT/f"{arm}-{seed}.json")
    return np.asarray(p["ensemble"]),p["bound"]


def policy(seed,own,foe,arm,audit):
    ordinary=cross.incumbent.policy(seed,own,foe,"modalreply")
    coef,bound=model_for(arm,seed)
    def act(m,view,raw):
        audit["requests"]+=1
        def plan(*args):
            res,record=study.search.capture(*args)
            if record is None:return res
            b=study.options(raw,seed,view,res,record)
            if b is None:return res
            audit["eligible"]+=1
            b["embeddings"]={seed:b["embedding"]}
            x=design(b,seed);base=np.asarray(b["scores"]);prior=base-base[0]
            gain=(x@coef.T).clip(-bound,bound)+prior[:,None]
            guaranteed=gain.min(1);picked=int(np.argmax(guaranteed))
            if guaranteed[picked]<=1e-9:return res
            audit["changed"]+=1
            return dict(res,action=b["actions"][picked])
        with patch.object(league,"plan",plan):return ordinary(m,view,raw)
    return act


def version(arm,seed):
    files=[Path(__file__),study.OUT/"fit-inputs.json",study.OUT/f"{arm}-{seed}.json",
           cross.incumbent.OUT/"versions"/f"modalreply-{seed}.json"]
    path=study.OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(path,{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files})
    return path


def play(job):
    arm,t=job
    if arm=="parent":return cross.incumbent.ev.play(job)
    audit=dict(requests=0,eligible=0,changed=0)
    def factory(mode,seed,own,foe,role,checkpoint=None):
        if role!="candidate":return data.context.ORIGINAL(mode,seed,own,foe,role,checkpoint)
        return policy(seed,own,foe,arm,audit)
    with patch.object(league,"battle_policy",factory):league.play(t)
    _,_,s,shift,i,d,op,own,foe,_=t
    assert audit["requests"]>0
    league.write_locked(study.RUN/"actions"/arm/f"{s}-{shift}-{i}-{d}-{op}.json",
            dict(seed=s,offset=shift,pair=i,direction=d,opponent=op,own=own,foe=foe,**audit))


def evaluate(jobs):
    ev=cross.incumbent.ev.evaluation
    ref=cross.incumbent.reference
    def run(a,panel):
        with patch.object(ref,"version",version),patch.object(ref,"pair",SimpleNamespace(OUT=study.OUT)),patch.object(ref,"play",play):
            ref.run(a,panel,jobs)
    results={}
    for arm in ARMS:
        run(arm,"screen");score=ev.verify(arm,"screen",640)
        score["against_incumbent"]=ev.compare(ev.label("modalreply"),ev.label(arm),"screen",list(data.SEEDS))
        confirmation=None
        if score["weighted_score"]>=.70:
            run(arm,"full");run("parent","full")
            with patch.dict(league.PANELS,{"confirmation":(5,9)}):confirmation=ev.verify(arm,"confirmation",1280)
        records=[data.read(p) for p in (study.RUN/"actions"/arm).glob("*.json")]
        rows=[r for r in records if r["offset"]==1]
        assert len(rows)==640
        results[arm]=dict(screen=score,confirmation=confirmation,actions={k:sum(r[k] for r in rows) for k in ("requests","eligible","changed")})
    direct=ev.compare(ev.label(ARMS[0]),ev.label(ARMS[1]),"screen",list(data.SEEDS))
    league.write_locked(study.OUT/"verified.json",dict(results=results,mixed_vs_incumbent_only=direct))
    print({a:r["screen"]["weighted_score"] for a,r in results.items()},direct["weighted_delta"],flush=True)


def report():
    for k in ("roots","endings","fit","screen"):
        assert int((study.RUN/f"{k}.status").read_text())==0
    matrix=data.read(study.OUT/"matrix.json");rows=matrix["slots"]
    res=data.read(study.OUT/"verified.json");parent=data.read(cross.incumbent.OUT/"verified.json")["screen"]
    def signed(d):
        lo,hi=d["paired_95_ci"]
        return f"{100*d['weighted_delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
    different=sum(r["actual"]=="challenger" for r in rows)
    public_different=sum(r["mixed"]=="challenger" and r["boards"]["incumbent"]["digest"]!=r["boards"]["challenger"]["digest"] for r in rows)
    count=len(rows)
    direct=res["mixed_vs_incumbent_only"]
    md=["# Training on positions the challenger reaches","",
        f"Using challenger trajectories for half the training games changed full-game league score by {signed(direct)} percentage points relative to training on incumbent trajectories. Every candidate played the same 640 native-preview games on Sketch5.",
        "","| Policy | Weighted win rate | Change from incumbent, points [paired 95%] | Changed decisions / eligible |",
        "|---|---:|---:|---:|",f"| Frozen modal-reply incumbent | {parent['weighted_score']:.2%} | Reference | — |"]
    for arm,name in zip(ARMS,NAMES,strict=True):
        r=res["results"][arm];s=r["screen"];a=r["actions"]
        md.append(f"| {name} | {s['weighted_score']:.2%} | {signed(s['against_incumbent'])} | {a['changed']}/{a['eligible']} |")
    md+=["",f"Of {matrix['proposed']} proposed fitting matchups, {matrix['kept']} supplied complete four-action decisions on both routes and both simulator seeds. Each arm used {count} training decisions and {count*16:,} terminal labels. Exactly {count//2} mixed-arm decisions came from the challenger. Its selected prefix or move set differed on {different} of them and the public observation differed on {public_different}. Counting shared labels once, this required {(count+different)*16:,} new terminal games.",
        "","Both critics predicted each alternative’s terminal win advantage over the original move using the same public search statistics and frozen transformer command representations. Each policy selected a new joint move only when all four fitting-fixture bootstrap critics predicted a gain. The challenger only generated the positions before the measured decision. The incumbent played later turns in every measured branch.",
        "","| Opponent | Weight | Incumbent wins | Incumbent-trained wins | Mixed-trained wins |","|---|---:|---:|---:|---:|"]
    weights=data.read(league.OUT/"weights.json")["weights"]
    for op in league.OPPONENTS:
        scores=[v["per_opponent"][op] for v in (parent,*(res["results"][a]["screen"] for a in ARMS))]
        md.append(f"| {op} | {weights[op]:.2%} | "+" | ".join(f"{s['wins']}/{s['games']}" for s in scores)+" |")
    pairs=data.read(data.OUT/"team-matrices.json")["offsets"]["1"]
    md+=["","Both sides used native BC preview. All 16 pairs below played in both directions against all five opponents with checkpoint seeds 2–5.","",
        "| Matchup | Matchup | Matchup | Matchup |","|---|---|---|---|"]
    for i in range(0,len(pairs),4):md.append("| "+" | ".join(" ↔ ".join(z) for z in pairs[i:i+4])+" |")
    md.append("")
    for a,n in zip(ARMS,NAMES,strict=True):
        if res["results"][a]["confirmation"]:
            s=res["results"][a]["confirmation"];md.append(f"{n} scored {s['weighted_score']:.2%} on the separate {s['games']:,}-game confirmation.")
    if not any(r["confirmation"] for r in res["results"].values()):md.append("Neither candidate reached the 70% screen threshold for the separate 1,280 games.")
    md+=["","[Protocol](protocol.md) · [Exact training positions, pairings and native fours](matrix.json) · [Verified league results](verified.json) · [Every league fixture and submitted four](../sketch5-mb-contextual-reply-learning/team-matrices.json)"]
    (study.OUT/"README.md").write_text("\n".join(md)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("fit","screen","report"));ap.add_argument("--jobs",type=int,default=36)
    args=ap.parse_args();data.init()
    if args.stage=="fit":fit()
    elif args.stage=="screen":evaluate(args.jobs)
    else:report()

