"""Check matched scores, model-team separation, and the two documented runtime repairs."""
import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np

import mb_joint_proposal_width as width

source,heads=width.source,width.heads
data,league=width.data,width.league
OUT=data.ROOT/"results/sketch5-mb-seventy"


def sha(data_bytes):return hashlib.sha256(data_bytes).hexdigest()


def verified_hash(path,expected):
    p=data.ROOT/path
    actual=league.v1.filehash(p)
    if actual==expected:return
    code=p.read_text()
    fixes={
        "scripts/mb_champion_proposal_coverage.py":('    if len(words)==1:return (words[0],words[0],"")\n',""),
        "scripts/mb_coupled_shortlist_choice.py":("match=data.Match(independent=True)","match=data.Match()")}
    assert path in fixes,(path,expected,actual)
    new,old=fixes[path]
    assert code.count(new)==1 and sha(code.replace(new,old).encode())==expected,(path,actual)


def main():
    prior=heads.study.prior
    all_studies=[(source.OUT,source.ARMS),(prior.conservative.OUT,prior.conservative.ARMS),
                 (prior.fallen.OUT,prior.fallen.ARMS),(prior.OUT,prior.ARMS),(heads.OUT,heads.ARMS),(width.OUT,width.ARMS)]
    w=data.read(league.OUT/"weights.json")["weights"]
    assert np.isclose(sum(w.values()),1)
    pairs={};reports={}
    for folder,arms in all_studies:
        run=data.ROOT/"runs"/folder.name
        assert all((run/(k+".status")).read_text().strip()=="0" for k in ("lock","games","select","screen","report"))
        manifest=data.read(folder/"inputs.json")
        for path,digest in manifest["hashes"].items():verified_hash(path,digest)
        sel=data.read(folder/"selection.json");rows=sel["fixtures"]
        assert len(rows)==128 and len(manifest["matrix"])==len(rows)
        assert set(r["seed"] for r in rows)==set(data.SEEDS)
        assert all(sum(r["seed"]==seed for r in rows)==32 for seed in data.SEEDS)
        outcomes=[]
        for f,meta in zip(rows,manifest["matrix"],strict=True):
            assert all(f[k]==v for k,v in meta.items())
            games=[data.read(run/"games"/arm/f"{f['index']}-{f['direction']}.json") for arm in arms]
            for g in games:
                assert all(g[k]==f[k] for k in (*meta,"lineup","opp_lineup"))
            scores=[g["score"] for g in games];assert scores==f["scores"]
            outcomes.append(scores)
        keys={tuple(sorted((r["own"],r["foe"]))) for r in rows}
        assert len(keys)==64
        for i in range(64):
            a,b=[r for r in rows if r["index"]==i]
            assert (a["own"],a["foe"],a["op"],a["seed"])==(b["foe"],b["own"],b["op"],b["seed"])
        pairs[folder.name]=keys
        values=np.asarray(outcomes)
        rates=sum(weight*values[[r["op"]==op for r in rows]].mean(0) for op,weight in w.items())
        np.testing.assert_allclose(rates,[sel["scores"][a] for a in arms],atol=1e-12,rtol=0)
        official=data.read(folder/"verified.json")
        if official["screen"]:
            sc=official["screen"];assert sc["games"]==640 and len(sc["seeds"])==4
            if sc["weighted_score"]>=.70:assert official["confirmation"]["games"]==1280
            else:assert official["confirmation"] is None
        reports[folder.name]=dict(full_games=len(rows)*len(arms),weighted_scores=dict(zip(arms,rates.tolist(),strict=True)),
                                  promoted=sel["selected"],screen=official["screen"] and official["screen"]["weighted_score"],
                                  confirmation=official["confirmation"] and official["confirmation"]["weighted_score"])
    assert all(a.isdisjoint(b) for a,b in combinations(pairs.values(),2))
    training={league.v1.filehash(data.ROOT/r[k]) for r in data.read(source.OUT/"boards.json") if not r["validation"] for k in ("own","foe")}
    evaluation={league.v1.filehash(data.ROOT/p) for group in pairs.values() for pair in group for p in pair}
    assert training.isdisjoint(evaluation)
    repairs=["The first proposal-panel worker could not parse a legal one-token command. The parser now encodes a single token directly. Successful games were retained and every missing game was played with its original fixture.",
             "The two-head feature collector initially closed the shared simulator after a replay. The recovery gave each replay its own simulator. All 128 fitting boards were restored and their exact public observation digests checked before extracting features."]
    summary=dict(studies=reports,unique_full_game_roster_pairs=sum(map(len,pairs.values())),training_rosters=len(training),
                 validation_rosters=len(evaluation),runtime_repairs=repairs)
    league.write_locked(OUT/"champion-training-verification.json",summary)
    print("Independently verified",sum(r["full_games"] for r in reports.values()),"full-game results across",len(pairs),"disjoint panels.")


if __name__=="__main__":main()

