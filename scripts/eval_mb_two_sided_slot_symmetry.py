"""Cross opposing forecast coordinates with allied PPO proposal coordinates in full games."""
import argparse
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np

import mb_two_sided_slot_symmetry as study
import eval_mb_competitive_final_ppo as panel
import eval_mb_onpolicy_final_critic as critic

s,data,league,OUT,RUN=study.s,study.data,study.league,study.OUT,study.RUN
NATIVE,ALLY,FOE,BOTH=s.PARENT,study.mirror.ALL,"opposingslotsppo","twosidedslotsppo"
ARMS=(NATIVE,ALLY,FOE,BOTH)


@lru_cache(maxsize=1)
def mode():
    return data.read(OUT/"forecast.json")["selected"]


def path(row,arm):
    if arm==ALLY:return critic.path(row,ALLY)
    return RUN/"games"/arm/f"{row['index']}-{row['direction']}.json"


def policy(seed,arm,own,foe,audit):
    core=study.mirror.policy(seed,ALLY if arm in (ALLY,BOTH) else NATIVE,own,foe,audit)
    if arm in (NATIVE,ALLY):return core
    def decide(m,v,raw):
        def forecast(*args):
            audit["forecast_calls"]=audit.get("forecast_calls",0)+1
            return study.forecast(*args,mode=mode())
        with patch.object(study.archive,"encodings",forecast):
            return core(m,v,raw)
    return decide


def game(job):
    runner=s.old.exp.games
    with patch.object(runner,"RUN",RUN),patch.object(runner,"policy",policy):
        runner.game(job)


def games(jobs):
    if mode() is None:return
    files=[Path(__file__),OUT/"inputs.json",OUT/"forecast.json",critic.OUT/"parity.json"]
    league.write_locked(OUT/"game-lock.json",{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files})
    rows=data.read(OUT/"inputs.json")["matrix"]
    todo=[(r,a) for a in (NATIVE,FOE,BOTH) for r in rows if not path(r,a).exists()]
    order=np.random.default_rng(651342).permutation(len(todo))
    s.old.exp.pool(game,[todo[i] for i in order],jobs)


def select():
    if mode() is None:
        league.write_locked(OUT/"selection.json",dict(selected=None,scores={},reason="opponent forecast gate"))
        return
    rows=[]
    for r in data.read(OUT/"inputs.json")["matrix"]:
        g=[data.read(path(r,a)) for a in ARMS]
        assert all(x[k]==g[0][k] for x in g for k in (*r,"lineup","opp_lineup"))
        rows.append(dict(**r,lineup=g[0]["lineup"],opp_lineup=g[0]["opp_lineup"],
            scores=[x["score"] for x in g],calls=[x["audit"].get("forecast_calls",0) for x in g],digests=[x["digest"] for x in g]))
    assert all(sum(r["calls"][j] for r in rows)>0 for j in (2,3))
    point=np.zeros(4)
    boot=np.zeros((24000,4))
    by={}
    rng=np.random.default_rng(712339)
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        group=[r for r in rows if r["op"]==op]
        values=[]
        for i in sorted({v["index"] for v in group}):
            a,b=sorted((v for v in group if v["index"]==i),key=lambda v:v["direction"])
            assert (a["own"],a["foe"],a["seed"])==(b["foe"],b["own"],b["seed"])
            values.append(np.mean((a["scores"],b["scores"]),axis=0))
        x=np.array(values)
        by[op]=x.mean(0).tolist()
        point+=w*x.mean(0)
        boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    vectors={"ally_only":[-1,1,0,0],"foe_only":[-1,0,1,0],"foe_on_ally":[0,-1,0,1],"both":[-1,0,0,1],"interaction":[1,-1,-1,1]}
    contrasts={k:dict(delta=float(point@v),interval=np.quantile(boot@v,[.025,.975]).tolist()) for k,v in vectors.items()}
    candidate=int(np.argmax(point[2:]))+2
    promoted=ARMS[candidate] if point[candidate]>=point[:2].max()+.01-1e-12 else None
    league.write_locked(OUT/"selection.json",dict(selected=promoted,scores=dict(zip(ARMS,point.tolist(),strict=True)),
                paired=contrasts,by_opponent=by,fixtures=rows))
    print(point.tolist(),contrasts,promoted,flush=True)


def version(arm,seed):
    refs=[OUT/"game-lock.json",OUT/"selection.json",study.mirror.OUT/"versions"/f"{ALLY}-{seed}.json"]
    dest=OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(dest,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    return dest


def benchmark(job):
    arm,t=job
    if arm=="parent":return s.old.base.labels.inc.ev.play(job)
    def factory(mode,seed,own,foe,role,checkpoint=None):
        if role=="candidate":return policy(seed,arm,own,foe,{})
        return data.context.ORIGINAL(mode,seed,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):
        league.play(t)


def screen(jobs):
    with patch.object(panel,"OUT",OUT),patch.object(panel,"version",version),patch.object(panel,"benchmark",benchmark):
        panel.screen(jobs)
    selected=data.read(OUT/"selection.json")["selected"]
    if selected:
        e=panel.league_eval
        league.write_locked(OUT/"against-slot-average.json",e.compare(e.label(ALLY),e.label(selected),"screen",list(data.SEEDS)))


def report():
    steps={k:int((RUN/f"{k}.status").read_text()) for k in ("forecast","games","select","screen")}
    assert not any(steps.values())
    r=data.read(OUT/"selection.json")
    verified=data.read(OUT/"verified.json")
    league.write_locked(OUT/"audit.json",dict(stages=steps,forecast=mode(),fixtures=len(r.get("fixtures",[]))))
    if mode() is None:return
    md=["# Coordinate averaging for both sides of a doubles turn","",
        f"The {mode()} opponent forecast passed the move-prediction comparison. We crossed it with averaging the ally PPO proposals on 128 matched games across four seeds. Each cell used eight candidate commands, eight public worlds and three turns of search.","",
        "| Allied PPO | Opposing forecast | Weighted score |","|---|---|---:|"]
    for i,a in enumerate(ARMS):
        md.append(f"| {['Native','Averaged'][i%2]} | {['Original','Averaged'][i//2]} | {r['scores'][a]:.2%} |")
    for k,title in (("foe_only","Averaging the opponent alone"),("foe_on_ally","Adding the opponent average to the averaged ally"),("interaction","The interaction between the two changes")):
        d=r["paired"][k];lo,hi=d["interval"]
        md+=["",f"{title} changed score by {100*d['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]."]
    if verified["screen"]:
        d=data.read(OUT/"against-slot-average.json");lo,hi=d["paired_95_ci"]
        md+=["",f"The promoted player scored {verified['screen']['weighted_score']:.2%} on the 640-game frozen league, a paired change of {100*d['weighted_delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}] from the 66.79% player."]
    else:md+=["","Neither new cell cleared both fixed controls by the required one point."]
    if verified["confirmation"]:md+=["",f"The independent 1,280-game panel scored {verified['confirmation']['weighted_score']:.2%}."]
    md+=["","[Forecast validation](forecast.md) · [Every matchup, seed, four and outcome](selection.json) · [Team matrix and six-Pokémon roster key](../sketch5-mb-onpolicy-final-critic/team-matrix.md) · [League verification](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    print("\n".join(md[:13]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("games","select","screen","report"))
    p.add_argument("--jobs",type=int,default=36)
    args=p.parse_args()
    data.init()
    if args.stage=="games":games(args.jobs)
    elif args.stage=="select":select()
    elif args.stage=="screen":screen(args.jobs)
    else:report()

