"""Separate proposer, chooser and repeated use on the physical-order PPO selection games."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import audit_mb_fallen_allies as replay
import eval_mb_physical_joint_ppo as ev

study,c,data,league,s,OUT,RUN=ev.study,ev.c,ev.data,ev.league,ev.s,ev.OUT,ev.RUN
PROP,CHOICE,ONCE="physicalproposercomponent","physicalchoosercomponent","physicalonce"
ARMS=(study.BASE,PROP,CHOICE,study.PHYSICAL,ONCE)


def lock():
    refs=[Path(__file__),OUT/"component-protocol.md",OUT/"selection.json",OUT/"recount.json",
          OUT/(study.PHYSICAL+".json"),Path(study.__file__),Path(ev.__file__)]
    league.write_locked(OUT/"components-lock.json",study.j.manifest(refs))


def policy(seed,arm,own,foe,audit):
    a,b=study.head(study.PHYSICAL)
    if arm==CHOICE:
        def fixed(_):return np.zeros_like(a),b
        with patch.object(study,"head",fixed):return study.policy(seed,study.PHYSICAL,own,foe,audit)
    assert arm==PROP
    player=study.p.previous.Player(seed,own,foe,study.BASE,audit)
    player.arm=study.p.previous.PROPOSE;player.params=(a,None)
    return lambda match,view,raw:player.play(match,view,raw)[0]


def game(job):
    runner=s.old.exp.games
    with patch.object(runner,"RUN",RUN),patch.object(runner,"policy",policy):runner.game(job)


def games(jobs):
    rows=data.read(OUT/"inputs.json")["matrix"]
    tasks=[(r,a) for r in rows for a in (PROP,CHOICE) if not ev.path(r,a).exists()]
    rng=np.random.default_rng(8520109)
    s.old.exp.pool(game,[tasks[j] for j in rng.permutation(len(tasks))],jobs)


def one_path(r):
    return RUN/"first-change"/f"{r['index']}-{r['direction']}.json"


def intervene(r):
    with patch.object(replay,"study",study):
        incumbent,h0,a=replay.run(r,study.BASE)
        learned,h1,b=replay.run(r,study.PHYSICAL)
        assert [incumbent,learned]==[r["scores"][0],r["scores"][2]] and [h0,h1]==[r["digests"][0],r["digests"][2]]
        left,right=next((x,y) for x,y in zip(a,b) if x["action"]!=y["action"])
        assert left["digest"]==right["digest"] and left["step"]==right["step"]
        outcome,_,_=replay.run(r,study.BASE,right)
    league.write_locked(one_path(r),dict(index=r["index"],direction=r["direction"],seed=r["seed"],op=r["op"],
        sim=r["sim"],own=r["own"],foe=r["foe"],lineup=r["lineup"],opp_lineup=r["opp_lineup"],
        before=left,after=right,scores=[incumbent,outcome,learned],hashes=[h0,h1]))


def once(jobs):
    rows=data.read(OUT/"selection.json")["fixtures"]
    changed=[r for r in rows if r["digests"][0]!=r["digests"][2]]
    s.old.exp.pool(intervene,[r for r in changed if not one_path(r).exists()],jobs)


def report():
    for k in ("component-lock","mixed-games","first-change"):assert (RUN/(k+".status")).read_text().strip()=="0"
    assert all(league.v1.filehash(data.ROOT/f)==v for f,v in data.read(OUT/"components-lock.json").items())
    weights=data.read(league.OUT/"weights.json")["weights"]
    rows=[];cases=[]
    for r in data.read(OUT/"inputs.json")["matrix"]:
        g=[data.read(ev.path(r,arm)) for arm in ARMS[:4]]
        assert all(all(v[k]==z for k,z in r.items()) and v["lineup"]==g[0]["lineup"] and v["opp_lineup"]==g[0]["opp_lineup"] for v in g)
        if g[0]["digest"]==g[3]["digest"]:score=g[0]["score"]
        else:
            trace=data.read(one_path(r));cases.append(trace);score=trace["scores"][1]
            assert [g[0]["digest"],g[3]["digest"]]==trace["hashes"]
        rows.append(dict(**r,lineup=g[0]["lineup"],opp_lineup=g[0]["opp_lineup"],
                         scores=[*[v["score"] for v in g],score],digests=[v["digest"] for v in g]))
    z=ev.ev.statistics(rows,ARMS,weights)
    vals=[dict(r,scores=[0.,r["scores"][3]-r["scores"][2]-r["scores"][1]+r["scores"][0]]) for r in rows]
    z["interaction"]=ev.ev.statistics(vals,("zero","interaction"),weights)["paired"]["interaction/zero"]
    z["changed_transcripts"]=len(cases)
    league.write_locked(OUT/"components.json",z)
    md=["# Which part of physical-order PPO changed the outcome?","",
        "This analysis followed the primary scores. The trained proposer and chooser are identical to the physical-order PPO challenger. All four deployed combinations have the same search and preview budget. The final row is an offline intervention that changes the first differing move and gives control back to ordinary search.","",
        "| Policy | First 128 | Second 128 | Weighted full-game score | Change vs ordinary search, points [95%] |","|---|---:|---:|---:|---:|"]
    for i,(arm,name) in enumerate(zip(ARMS,("Ordinary search","Learned proposer only","Learned final chooser only","Both learned heads","First differing order only"),strict=True)):
        d=z["paired"].get(arm+"/"+study.BASE)
        md.append(f"| {name} | {z['panels'][0][i]:.2%} | {z['panels'][1][i]:.2%} | {z['scores'][arm]:.2%} | {ev.ev.display(d) if d else 'Reference'} |")
    md+=["",f"The proposer–chooser interaction was {ev.ev.display(z['interaction'])} points. Relative to using both heads throughout, using their first changed order and then reverting to ordinary search changed the score by {ev.ev.display(z['paired'][ONCE+'/'+study.PHYSICAL])} points. Both complete original transcripts were independently reproduced on all {len(cases)} fixtures where the full-game input log differed.","",
         "| Opponent | Ordinary | Proposer only | Chooser only | Both | First change only |","|---|---:|---:|---:|---:|---:|"]
    for op,v in z["by_opponent"].items():md.append("| "+op+" | "+" | ".join(f"{t:.2%}" for t in np.mean(v,axis=0))+" |")
    md+=["","[Post-result diagnostic protocol](component-protocol.md) · [All paired results](components.json) · [Exact teams and native fours](teams.md) · [Registered primary comparison](README.md)"]
    (OUT/"components.md").write_text("\n".join(md)+"\n");print("\n".join(md),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("lock","games","once","report"));ap.add_argument("--jobs",type=int,default=36)
    a=ap.parse_args();data.init()
    if a.stage=="games":games(a.jobs)
    elif a.stage=="once":once(a.jobs)
    else:{"lock":lock,"report":report}[a.stage]()

