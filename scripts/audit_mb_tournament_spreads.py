"""Score locked public forecasts and a validation-only diagnostic with the true spreads."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import mb_tournament_spread_belief as study

data,league,OUT,RUN=study.data,study.league,study.OUT,study.RUN
ORACLE="validationprivatespreads"


def prediction_path(r):
    return RUN/"stat-predictions"/f"{Path(r['foe']).stem}.json"


def predict(r):
    dest=prediction_path(r)
    if dest.exists():
        return
    public,prior=league.public_info(r["own"],r["foe"],r["seed"])
    profiles=[prior["profiles"],*[study.revise(public,prior,a)["profiles"] for a in study.ARMS[1:]]]
    league.write_locked(dest,dict(foe=r["foe"],own=r["own"],seed=r["seed"],profiles=profiles,roster=[q[0] for q in public]))


def predictions(jobs):
    rows={}
    for r in data.read(OUT/"inputs.json")["matrix"]:
        rows.setdefault(r["foe"],r)
    study.s.old.exp.pool(predict,[r for r in rows.values() if not prediction_path(r).exists()],jobs)
    league.write_locked(OUT/"prediction-lock.json",{str(prediction_path(r).relative_to(data.ROOT)):league.v1.filehash(prediction_path(r)) for r in rows.values()})


def calibration():
    manifest=data.read(OUT/"prediction-lock.json")
    rows=[]
    for path,expected in sorted(manifest.items()):
        assert league.v1.filehash(data.ROOT/path)==expected
        pred=data.read(data.ROOT/path)
        true={q[0]:sp for q,sp in study.source_team(pred["foe"])}
        assert set(true)==set(pred["roster"])
        stats=[]
        for profiles in pred["profiles"]:
            vals=[]
            for species,spread in true.items():
                target=study.stat_values(species,[spread])[0]
                x=study.stat_values(species,[p[species] for p in profiles])
                vals.append([study.score(target,x,np.ones(len(x))/len(x)),abs(float(x[:,5].mean())-target[5])])
            stats.append(np.mean(vals,axis=0).tolist())
        rows.append(dict(foe=pred["foe"],own=pred["own"],seed=pred["seed"],scores=stats))
    x=np.array([r["scores"] for r in rows])
    rng=np.random.default_rng(814020)
    boot=x[rng.integers(len(x),size=(16000,len(x)))].mean(1)
    changes={}
    for i,a in enumerate(study.ARMS[1:],1):
        changes[a]=dict(mean=float(np.mean(x[:,i,0]-x[:,0,0])),ci=np.quantile(boot[:,i,0]-boot[:,0,0],[.025,.975]).tolist())
    league.write_locked(OUT/"calibration.json",dict(teams=len(rows),stats=x.mean(0).tolist(),changes=changes,fixtures=rows))


def oracle_policy(seed,arm,own,foe,audit):
    assert arm==ORACLE
    allowed=set(data.read(study.s.OUT/"inputs.json")["validation_teams"])
    assert own in allowed and foe in allowed
    exact={q[0]:v for q,v in study.source_team(foe)}
    def substitute(public,prior):
        assert set(exact)==set(prior["profiles"][0])
        return dict(prior,profiles=[exact]*4)
    return study.injected(seed,own,foe,audit,substitute)


def oracle_game(r):
    runner=study.s.old.exp.games
    with patch.object(runner,"RUN",RUN),patch.object(runner,"policy",oracle_policy):
        runner.game((r,ORACLE))


def oracle(jobs):
    rows=[r for r in data.read(OUT/"inputs.json")["matrix"] if r["panel"]==0]
    refs=[OUT/"inputs.json",Path(__file__),Path(study.__file__)]
    league.write_locked(OUT/"oracle-lock.json",{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    tasks=[r for r in rows if not (RUN/"games"/ORACLE/f"{r['index']}-{r['direction']}.json").exists()]
    study.s.old.exp.pool(oracle_game,tasks,jobs)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("predictions","calibrate","oracle"));p.add_argument("--jobs",type=int,default=14)
    args=p.parse_args();data.init()
    if args.stage=="calibrate":
        calibration()
    else:
        (predictions if args.stage=="predictions" else oracle)(args.jobs)

