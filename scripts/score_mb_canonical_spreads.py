"""Align a listed Mega form to its public preview form in diagnostic target sheets."""
import argparse
from pathlib import Path
from unittest.mock import patch
from poke_env.battle import Pokemon

import audit_mb_tournament_spreads as audit

study=audit.study
SOURCE=study.source_team


def aligned(path):
    rows=SOURCE(path)
    public=set(study.data.read(audit.prediction_path({"foe":path}))["roster"])
    exact={q[0] for q,_ in rows}
    result=[]
    for q,spread in rows:
        species=q[0]
        if species not in public:
            assert "mega" in species
            family=Pokemon(gen=9,species=species).base_species
            choices=[k for k in public-exact if Pokemon(gen=9,species=k).base_species==family]
            assert len(choices)==1
            species=choices[0]
        result.append(((species,*q[1:]),spread))
    assert {q[0] for q,_ in result}==public
    return result


def game(r):
    with patch.object(study,"source_team",aligned):
        audit.oracle_game(r)


def main(stage,jobs):
    refs=[Path(__file__),Path(audit.__file__),audit.OUT/"prediction-lock.json"]
    if stage=="calibrate":
        changes={}
        for f in (audit.RUN/"stat-predictions").glob("*.json"):
            path=study.data.read(f)["foe"]
            names=[(a[0],b[0]) for (a,x),(b,y) in zip(SOURCE(path),aligned(path),strict=True) if a[0]!=b[0] and x==y]
            if names:changes[path]=names
        study.league.write_locked(audit.OUT/"diagnostic-form-alignment.json",dict(changes=changes,hashes={
            str(p.relative_to(study.data.ROOT)):study.league.v1.filehash(p) for p in refs},
            scope="Target roster species identifiers and the private diagnostic; the public player, predictions, priors and games are unchanged."))
        with patch.object(study,"source_team",aligned):
            audit.calibration()
    else:
        rows=[r for r in study.data.read(audit.OUT/"inputs.json")["matrix"] if r["panel"]==0]
        tasks=[r for r in rows if not (audit.RUN/"games"/audit.ORACLE/f"{r['index']}-{r['direction']}.json").exists()]
        study.s.old.exp.pool(game,tasks,jobs)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("calibrate","oracle"));p.add_argument("--jobs",type=int,default=12)
    arg=p.parse_args();study.data.init();main(arg.stage,arg.jobs)

