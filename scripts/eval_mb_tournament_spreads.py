"""Evaluate two legal learned world priors separately from a private-stat diagnostic."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import audit_mb_tournament_spreads as audit
import eval_mb_rollout_precision as experiments
import mb_tournament_spread_belief as study

data,league,OUT,RUN,ARMS=study.data,study.league,study.OUT,study.RUN,study.ARMS


def path(r,arm):
    if arm==study.BASE:
        return experiments.path(r,arm)
    return RUN/"games"/arm/f"{r['index']}-{r['direction']}.json"


def game(job):
    runner=study.s.old.exp.games
    with patch.object(runner,"RUN",RUN),patch.object(runner,"policy",study.policy):
        runner.game(job)


def games(jobs):
    files=[OUT/"inputs.json",OUT/"fitted.json",Path(__file__),Path(study.__file__)]
    league.write_locked(OUT/"game-lock.json",{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files})
    tasks=[(r,a) for r in data.read(OUT/"inputs.json")["matrix"] for a in ARMS[1:] if not path(r,a).exists()]
    rng=np.random.default_rng(718980)
    study.s.old.exp.pool(game,[tasks[i] for i in rng.permutation(len(tasks))],jobs)


def rows_for(arms,rows):
    records=[]
    for r in rows:
        g=[data.read(path(r,a)) for a in arms]
        assert all(all(v[k]==j for k,j in r.items()) and v["lineup"]==g[0]["lineup"] and v["opp_lineup"]==g[0]["opp_lineup"] for v in g)
        records.append(dict(**r,lineup=g[0]["lineup"],opp_lineup=g[0]["opp_lineup"],scores=[v["score"] for v in g],digests=[v["digest"] for v in g]))
    return records


def select():
    rows=rows_for(ARMS,data.read(OUT/"inputs.json")["matrix"])
    weights=data.read(league.OUT/"weights.json")["weights"]
    result=experiments.statistics(rows,ARMS,weights)
    point=result["scores"];p=np.asarray(result["panels"]);cal=data.read(OUT/"calibration.json")["changes"]
    eligible=[a for i,a in enumerate(ARMS) if i>0 and cal[a]["mean"]<0 and point[a]>=point[study.BASE]+.01-1e-12 and np.all(p[:,i]>=p[:,0]-1e-12)]
    result["selected"]=max(eligible,key=lambda a:(point[a],a==study.FULL)) if eligible else None
    league.write_locked(OUT/"selection.json",result)


def private_comparison():
    spec=[r for r in data.read(OUT/"inputs.json")["matrix"] if r["panel"]==0]
    rows=rows_for((*ARMS,audit.ORACLE),spec)
    rng=np.random.default_rng(962422);p=np.zeros(4);bs=np.zeros((16000,4))
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        group=[r for r in rows if r["op"]==op]
        x=np.array([np.mean([r["scores"] for r in group if r["index"]==i],axis=0) for i in sorted({r["index"] for r in group})])
        p+=w*x.mean(0);bs+=w*x[rng.integers(len(x),size=(len(bs),len(x)))].mean(1)
    league.write_locked(OUT/"private-diagnostic.json",dict(scores=p.tolist(),delta=p[-1]-p[0],
        interval=np.quantile(bs[:,-1]-bs[:,0],[.025,.975]).tolist(),fixtures=rows))


def version(arm,k):
    assert arm in ARMS[1:]
    refs=[OUT/"selection.json",OUT/"game-lock.json",OUT/"fitted.json",OUT/"inputs.json"]
    dest=OUT/"versions"/f"{arm}-{k}.json"
    league.write_locked(dest,{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    return dest


def benchmark(job):
    assert job[0] in ("parent",*ARMS[1:])
    module=experiments.previous.old.previous.onpolicy
    with patch.object(module,"policy",study.policy):
        module.benchmark(job)


def screen(jobs):
    driver=experiments.previous.old.previous
    with patch.object(driver,"OUT",OUT),patch.object(driver,"benchmark",benchmark),patch.object(driver,"version",version):
        driver.screen(jobs)


def report():
    import sys
    assert all((RUN/f"{k}.status").read_text().strip()=="0" for k in ("lock","fit","predictions","calibrate","games","oracle","compare-private","select","screen"))
    raw=data.read(OUT/"inputs.json")
    for refs in (raw["hashes"],raw["training_hashes"],data.read(OUT/"game-lock.json"),data.read(OUT/"oracle-lock.json")):
        assert all(league.v1.filehash(data.ROOT/k)==v for k,v in refs.items())
    r=data.read(OUT/"selection.json")
    rows=rows_for(ARMS,raw["matrix"])
    weights=data.read(league.OUT/"weights.json")["weights"]
    for i,a in enumerate(ARMS):
        recount=sum(w*np.mean([z["scores"][i] for z in rows if z["op"]==op]) for op,w in weights.items())
        np.testing.assert_allclose(recount,r["scores"][a],rtol=0,atol=1e-12)
    frozen=experiments.official(sys.modules[__name__],r["selected"],weights)
    league.write_locked(OUT/"recount.json",dict(official=frozen,scores=r["scores"]))
    c=data.read(OUT/"calibration.json");h=data.read(OUT/"private-diagnostic.json")
    md=["# Can learning hidden tournament stats improve the PPO search player?", "",
        f"Using {len(raw['bank'])} fitting rosters, we fitted retrieval weights by roster-level cross-validation. At play time the predictor received public species, ability, item, moves and roster composition. All four frozen PPO model seeds retained the same move candidates, native preview, reserve hypotheses, world budget and three-turn search. The held calibration used {c['teams']} opposing rosters.", "",
        "| Hidden-spread distribution | Held stat CRPS (lower is better) | Mean absolute Speed error | First 128 games | Second 128 games | Pooled score | Paired change vs original, points [95%] |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for i,(a,title) in enumerate(zip(ARMS,("Original prior","Two learned and two original profiles","Four learned profiles"),strict=True)):
        z=r["paired"].get(a+"/"+study.BASE)
        md.append(f"| {title} | {c['stats'][i][0]:.2f} | {c['stats'][i][1]:.2f} | {r['panels'][0][i]:.2%} | {r['panels'][1][i]:.2%} | {r['scores'][a]:.2%} | {experiments.display(z) if z else 'Reference'} |")
    md+=["",f"With the real private spread provided only to a separately isolated diagnostic, search scored {h['scores'][-1]:.2%} on the first 128 games compared with {h['scores'][0]:.2%} for the original. The paired difference was {experiments.display(h)} points. Exact spreads can still interact with inaccurate opponent move or continuation predictions, so this score is an empirical diagnostic rather than a theoretical upper bound.", "",
         f"The locked selection decision was {r['selected'] or 'no candidate advanced'}."]
    for key,z in frozen.items():
        md.append(f"The verified {key} score was {z['score']:.2%} on {z['games']} full games ({z['wins']} wins, {z['draws']} draws and {z['losses']} losses).")
    md+=["","[Exact shared teams, native fours and simulator seeds](../"+study.player.NAME+"/teams.md) · [All public-policy results](selection.json) · [Held hidden-stat forecasts](calibration.json) · [Separate private diagnostic](private-diagnostic.json) · [Locked protocol](protocol.md)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("games","select","screen","compare-private","report"));p.add_argument("--jobs",type=int,default=24)
    a=p.parse_args();data.init()
    if a.stage in ("games","screen"):
        (games if a.stage=="games" else screen)(a.jobs)
    else:
        {"select":select,"compare-private":private_comparison,"report":report}[a.stage]()

