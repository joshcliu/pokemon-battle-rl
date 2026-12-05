"""Verify every frozen or confirmation battle from its native game record."""
from collections import Counter
import hashlib
import inspect
from pathlib import Path

import numpy as np

import mb_search_guided_heads as guided

data,league,OUT=guided.data,guided.league,guided.OUT


def collect(label,shifts,count):
    folder=league.RUN/"games"/label
    rows=[data.read(p) for h in shifts for p in folder.glob(f"*-{h}-*.json")]
    chosen={}
    for r in rows:
        if r["shift"] in shifts:chosen[(r["seed"],r["shift"],r["pair"],r["direction"],r["opponent"])]=r
    assert len(chosen)==count and set(r["seed"] for r in chosen.values())==set(data.SEEDS)
    return chosen


def main():
    ev=guided.heads.compare.panel.league_eval
    selected=data.read(OUT/"selection.json")["selected"]
    v=data.read(OUT/"verified.json");assert selected
    weights=data.read(league.OUT/"weights.json")["weights"]
    inputs=data.read(OUT/"inputs.json")
    codepath=Path(guided.__file__)
    expected=inputs["hashes"][str(codepath.relative_to(data.ROOT))]
    previous='def benchmark(job):\n    with patch.object(heads,"policy",policy):heads.benchmark(job)\n'
    actual=codepath.read_text()
    current=hashlib.sha256(actual.encode()).hexdigest()
    assert current==expected or hashlib.sha256(actual.replace(inspect.getsource(guided.benchmark),previous).encode()).hexdigest()==expected
    for path,digest in inputs["hashes"].items():
        if data.ROOT/path!=codepath:assert league.v1.filehash(data.ROOT/path)==digest,path
    league.write_locked(OUT/"execution-provenance.json",dict(locked_source=expected,executed_source=current,
        change="The frozen-league dispatcher instantiates the candidate directly. The selection policy and all learned parameters match the locked version.",locked_inputs_verified=len(inputs["hashes"])))
    check={}
    used_pairs=set()
    used_simulator_seeds=set()
    for shift_key,label,shifts,count in (("screen","Frozen development",(1,),640),("confirmation","Independent confirmation",(5,9),1280)):
        metrics=v[shift_key]
        if metrics is None:continue
        g=collect(ev.label(selected),shifts,count)
        pairings={tuple(sorted((r["own"],r["foe"]))) for r in g.values()}
        simulator_seeds={r["sim"] for r in g.values()}
        assert len(pairings)==16*len(shifts) and pairings.isdisjoint(used_pairs)
        assert simulator_seeds.isdisjoint(used_simulator_seeds)
        used_pairs.update(pairings);used_simulator_seeds.update(simulator_seeds)
        reference=ev.label(guided.BASE) if shift_key=="screen" else v["confirmation"]["against_parent"]["baseline"]
        base=collect(reference,shifts,count)
        assert g.keys()==base.keys()
        by={};rates=[]
        for key,r in g.items():
            assert all(r[k]==base[key][k] for k in ("seed","shift","pair","direction","opponent","sim","seat","own","foe","lineup","opp_lineup"))
        for op,w in weights.items():
            cells=[(r,base[k]) for k,r in g.items() if r["opponent"]==op]
            assert len(cells)==count//5
            stats=[]
            for i in (0,1):
                tally=Counter(r[i]["reward"] for r in cells)
                assert set(tally)<=set((-1,0,1))
                wins,draws,losses=[tally[q] for q in (1,0,-1)]
                stats.append(dict(wins=wins,draws=draws,losses=losses,score=(wins+.5*draws)/len(cells)))
            by[op]=stats;rates.append(w*np.array([x["score"] for x in stats]))
        score,old=np.sum(rates,axis=0)
        np.testing.assert_allclose(score,metrics["weighted_score"],rtol=0,atol=1e-12)
        assert metrics["wins"]==sum(x[0]["wins"] for x in by.values())
        comparison=data.read(OUT/"against-corrected.json") if shift_key=="screen" else metrics["against_parent"]
        np.testing.assert_allclose(score-old,comparison["weighted_delta"],rtol=0,atol=1e-12)
        check[shift_key]=dict(candidate=score,reference=old,label=label,reference_id=reference,by_opponent=by,
                              games=count,delta=score-old,ci=comparison["paired_95_ci"])
        if shift_key=="confirmation":
            title=["# Exact independent confirmation games","",
                   "Each row shows the same opening on both players. The first two digits of each lineup are the leads.","",
                   "| Seed | Shift | Opponent | Our six | Their six | Our four | Their four | Seat | Battle seed | Candidate / reference |","|---:|---:|---|---|---|---|---|---|---:|---|"]
            for key,r in sorted(g.items()):
                outcome=" / ".join({-1:"L",0:"D",1:"W"}[x["reward"]] for x in (r,base[key]))
                title.append(f"| {r['seed']} | {r['shift']} | {r['opponent']} | {r['own']} | {r['foe']} | {r['lineup']} | {r['opp_lineup']} | {r['seat']} | {r['sim']} | {outcome} |")
            (OUT/"confirmation-team-matrix.md").write_text("\n".join(title)+"\n")
    assert ("confirmation" in check)==(check["screen"]["candidate"]>=.70)
    lines=["# Frozen league verification","",
           "The jointly trained proposer can supply two moves, each controlling both allied Pokémon. The PPO/search selector makes the final choice. Scores weight the heuristic and BC-reply champions at 32.5% each, with the other three opponents splitting the remaining 35%. Every result was recomputed from a native battle transcript record, matched by model seed, seat, team direction, simulator seed and both opening fours.",""]
    for k,row in check.items():
        lo,hi=row["ci"]
        lines+=[f"## {row['label']}","",
                f"The candidate scored **{row['candidate']:.2%}** over {row['games']} games. The matched reference {row['reference_id']} scored {row['reference']:.2%}. The paired difference was {100*row['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}].","",
                "| Opponent | Candidate W–D–L | Reference W–D–L |","|---|---:|---:|"]
        for op,x in row["by_opponent"].items():
            lines.append("| "+" | ".join([op,*["–".join(str(s[z]) for z in ("wins","draws","losses")) for s in x]])+" |")
        lines.append("")
    if "confirmation" in check:
        dev,repeat=check["screen"],check["confirmation"]
        lines+=["## Which matchups changed the aggregate?","",
                "Each row compares the same frozen player on different roster pairings. Its contribution is the change in that opponent's win rate multiplied by the original league weight.","",
                "| Opponent | Frozen 640 | Independent 1,280 | Contribution to score change, points |","|---|---:|---:|---:|"]
        total=0.
        for op,weight in weights.items():
            a,b=dev["by_opponent"][op][0]["score"],repeat["by_opponent"][op][0]["score"]
            contribution=weight*(b-a);total+=contribution
            lines.append(f"| {op} | {a:.2%} | {b:.2%} | {100*contribution:+.2f} |")
        np.testing.assert_allclose(total,repeat["candidate"]-dev["candidate"],atol=1e-12,rtol=0)
        parent_dev=v["screen"]["against_parent"]["weighted_delta"]
        parent_on_dev=dev["candidate"]-parent_dev
        lines.extend(["",f"With the same round-2 search reference on both panels, round 2 scored {parent_on_dev:.2%} on development and {repeat['reference']:.2%} on confirmation. The challenger's advantage over round 2 was {100*parent_dev:+.2f} and {100*repeat['delta']:+.2f} points respectively."])
        lines.append("")
    lines+=["[Exact 640-game team and lineup matrix](../sketch5-mb-fallen-allies/frozen-team-matrix.md) · [Study and selection controls](README.md)"]
    if "confirmation" in check:lines.append("[Exact 1,280-game confirmation matchups](confirmation-team-matrix.md)")
    league.write_locked(OUT/"league-recount.json",check)
    (OUT/"league-comparison.md").write_text("\n".join(lines)+"\n");print("\n".join(lines),flush=True)


if __name__=="__main__":main()

