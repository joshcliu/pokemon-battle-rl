"""Freeze calibration weights and score paired development games by opponent."""
import json
from pathlib import Path
import numpy as np
from mb_benchmark_league import OLD, OPPONENTS, OUT, PANELS, RUN, v1, write_locked

def read_rows(label,panel,seeds):
    rows=[]
    for seed in seeds:
        for shift in PANELS[panel]:
            for i in range(16):
                for d in (0,1):
                    family=[]
                    for op in OPPONENTS:
                        file=RUN/"games"/label/f"{seed}-{shift}-{i}-{d}-{op}.json"
                        r=json.loads(file.read_text())
                        assert (r["candidate"],r["seed"],r["shift"],r["pair"],r["direction"],r["opponent"])==(label,seed,shift,i,d,op)
                        assert r["reward"] in (-1,0,1)
                        family.append(r)
                    assert all(all(r[k]==family[0][k] for k in ("sim","seat","own","foe","lineup","opp_lineup")) for r in family)
                    rows.extend(family)
    return rows

def distribution(champs):
    return {op:champs/len(OLD) if op in OLD else (1-champs)/(len(OPPONENTS)-len(OLD)) for op in OPPONENTS}

def verify_archive(rows):
    oldfile=v1.OUT/"scores/round2-search-screen-2.jsonl"
    archived={(r["pair"],r["direction"],r["opponent"]):r for r in map(json.loads,oldfile.read_text().splitlines())}
    seen=0
    for r in rows:
        if r["opponent"] in OLD:continue
        a=archived[r["pair"],r["direction"],r["opponent"]]
        assert all(r[k]==a[k] for k in ("seed","sim","seat","own","foe","lineup","opp_lineup","reward","turns","decisions"))
        seen+=1
    assert seen==len(archived)==96

def lock(rows,by_op):
    verify_archive(rows)
    table=[]
    for percent in range(25,81,5):
        weights=distribution(percent/100)
        value=sum(weights[k]*by_op[k]["score"] for k in weights)
        table.append(dict(champions=percent,score=value))
    best=min(table,key=lambda x:(round(abs(x["score"]-.60),9),abs(x["champions"]-60)))
    write_locked(OUT/"weights.json",dict(weights=distribution(best["champions"]/100),target=.60,calibration_grid=table,
                                        calibration_score=best["score"],protocol_sha256=v1.filehash(OUT/"protocol.json")))
    return best

def interval(cells):
    shifts=sorted({key[0] for key in cells})
    rng=np.random.default_rng(7920)
    left=rng.multinomial(16,[1/16]*16,size=20000)
    right=rng.multinomial(16,[1/16]*16,size=20000)
    levels=list(sorted(cells))
    counts=np.column_stack([left[:,i] if len(shifts)==1 else left[:,i]*right[:,(i+s)%16] for s,i in levels])
    valid=counts.sum(1)>0
    return np.quantile((counts[valid]@np.array([cells[k] for k in levels]))/counts[valid].sum(1),[.025,.975]).tolist()

def score(label,panel,seeds):
    rows=read_rows(label,panel,seeds)
    per_op={}
    for op in OPPONENTS:
        rs=[r for r in rows if r["opponent"]==op]
        wins=sum(r["reward"]==1 for r in rs)
        draws=sum(r["reward"]==0 for r in rs)
        per_op[op]=dict(wins=wins,draws=draws,games=len(rs),score=(wins+.5*draws)/len(rs))
    if panel=="calibration" and label=="round2-heuristic" and seeds==[2]:
        lock(rows,per_op)
    mixture=json.loads((OUT/"weights.json").read_text())
    weights=mixture["weights"]
    spec=json.loads((OUT/"protocol.json").read_text())
    reserved=json.loads((v1.OUT/"rosters.json").read_text())
    protected={Path(x).stem for x in reserved["test_a"]+reserved["test_b"]}
    cells={}; seed_scores={}
    for r in rows:
        shift,i,d=r["shift"],r["pair"],r["direction"]
        pair=[Path(spec["team_a"][i]).stem,Path(spec["team_b"][(i+shift)%16]).stem]
        assert [r["own"],r["foe"]]==(pair[::-1] if d else pair)
        assert not protected.intersection(pair)
        v=weights[r["opponent"]]*(r["reward"]+1)/2
        cells[shift,i]=cells.get((shift,i),0)+v/(2*len(seeds))
        s=r["seed"]
        seed_scores[s]=seed_scores.get(s,0)+v/(32*len(PANELS[panel]))
    overall=sum(weights[k]*per_op[k]["score"] for k in weights)
    assert np.isclose(overall,np.mean(list(cells.values())))
    result=dict(label=label,panel=panel,seeds=seeds,games=len(rows),wins=sum(r["reward"]==1 for r in rows),
                draws=sum(r["reward"]==0 for r in rows),weighted_score=overall,interval=interval(cells),
                per_opponent=per_op,per_seed=seed_scores,per_pair={f"{k[0]}-{k[1]}":v for k,v in cells.items()},
                median_candidate_decision_s=float(np.median([t for r in rows for t in r["seconds"]])),
                weights_sha256=v1.filehash(OUT/"weights.json"))
    slug=label+"-"+panel+"-"+"-".join(map(str,seeds))
    v1.save(OUT/"scores"/(slug+".json"),result)
    (OUT/"scores"/(slug+".jsonl")).write_text("".join(json.dumps({k:v for k,v in r.items() if k!="seconds"})+"\n" for r in rows))
    print(slug,len(rows),overall,result["interval"],flush=True)
    return result
