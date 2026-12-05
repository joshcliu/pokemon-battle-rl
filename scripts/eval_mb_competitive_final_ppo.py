"""Play both final-action PPO policies from native preview and verify promoted league scores."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import train_mb_competitive_final_ppo as fit
import eval_mb_joint_iql as league_eval
from report_mb_belief_team_matrix import names

s,data,league=fit.s,fit.data,fit.league
OUT,RUN=s.OUT,s.RUN
ARMS=(s.PARENT,*fit.ARMS)
TITLES=("Frozen 65.94% incumbent","Uniform-turn PPO","Partner-sensitive-turn PPO")


def policy(seed,arm,own,foe,audit):
    ref=s.original.policy(seed,s.PARENT,own,foe,audit)
    if arm==s.PARENT and not audit.get("check_final"):
        return ref
    @torch.no_grad()
    def decide(m,view,raw):
        def final(*args):
            res,b=s.inspect_plan(args)
            if b is None:
                return res
            audit["eligible"]=audit.get("eligible",0)+1
            if arm==s.PARENT:
                assert b["actions"][int(np.argmax(b["win"]))]==res["action"]
                return res
            frame=s.actor.frame(seed,{k:v[0].numpy() for k,v in raw.items()},view,only=b["actions"])
            sample=fit.prepare(seed,frame,b["public"],b["win"])
            k=int(fit.trained(arm,seed)([sample])[0].argmax())
            audit["changed"]=audit.get("changed",0)+int(k!=0)
            audit["two_changed"]=audit.get("two_changed",0)+int(all(x!=y for x,y in zip(b["actions"][0],b["actions"][k])))
            return dict(res,action=b["actions"][k])
        with patch.object(s.original,"custom",final):
            return ref(m,view,raw)
    return decide


def path(row,arm):
    return RUN/"games"/arm/f"{row['index']}-{row['direction']}.json"


def game(job):
    with patch.object(s.old.exp.games,"RUN",RUN),patch.object(s.old.exp.games,"policy",policy):
        s.old.exp.games.game(job)


def games(arms,jobs):
    matrix=data.read(OUT/"inputs.json")["matrix"]
    refs=[Path(__file__),Path(s.__file__),OUT/"inputs.json",s.old.OUT/"control-lock.json"]
    if arms==fit.ARMS:
        refs.extend([Path(fit.__file__),OUT/"branches.json",*[fit.path(a,k) for a in arms for k in data.SEEDS]])
    league.write_locked(OUT/("learners-lock.json" if arms==fit.ARMS else "baseline-lock-v2.json"),
                        {str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    pending=[(r,a) for a in arms for r in matrix if not path(r,a).exists()]
    rng=np.random.default_rng(898313)
    s.old.exp.pool(game,[pending[j] for j in rng.permutation(len(pending))],jobs)
    if arms==(s.PARENT,):
        checks=[]
        for op in league.OPPONENTS:
            r=next(r for r in matrix if r["op"]==op)
            g=data.read(path(r,s.PARENT))
            m=data.Match()
            league.league_opponent(m,r["op"],r["own"],r["foe"])
            audit={"check_final":True}
            ref=policy(r["seed"],s.PARENT,r["own"],r["foe"],audit)
            m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
            torch.manual_seed(r["sim"]+700000000)
            while True:
                done,reward=m.step(ref(m,m.view,data.batch_obs(m.obs())))
                if done:break
            transcript=sha256(json.dumps(m.battle.input_log[2:],sort_keys=True,separators=(",",":")).encode()).hexdigest()
            assert transcript==g["digest"] and (1+reward)/2==g["score"] and audit.get("eligible",0)>0
            checks.append(dict(op=op,index=r["index"],digest=transcript,eligible=audit["eligible"]))
        league.write_locked(OUT/"parity.json",checks)


def select():
    rows=[]
    for r in data.read(OUT/"inputs.json")["matrix"]:
        g=[data.read(path(r,a)) for a in ARMS]
        assert all(x[k]==g[0][k] for x in g for k in (*r,"lineup","opp_lineup"))
        rows.append(dict(**r,lineup=g[0]["lineup"],opp_lineup=g[0]["opp_lineup"],scores=[x["score"] for x in g],
                         audit=[x["audit"] for x in g],digests=[x["digest"] for x in g]))
    point=np.zeros(3)
    boot=np.zeros((24000,3))
    by={}
    rng=np.random.default_rng(884412)
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        grp=[r for r in rows if r["op"]==op]
        pair=[]
        for i in sorted({r["index"] for r in grp}):
            a,b=sorted((r for r in grp if r["index"]==i),key=lambda v:v["direction"])
            assert (a["own"],a["foe"],a["seed"])==(b["foe"],b["own"],b["seed"])
            pair.append(np.mean([a["scores"],b["scores"]],0))
        x=np.array(pair)
        by[op]=x.mean(0).tolist()
        point+=w*x.mean(0)
        boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    metrics={}
    for i,j in ((1,0),(2,0),(2,1)):
        metrics[ARMS[i]+"/"+ARMS[j]]=dict(delta=float(point[i]-point[j]),interval=np.quantile(boot[:,i]-boot[:,j],[.025,.975]).tolist(),
                improved=sum(r["scores"][i]>r["scores"][j] for r in rows),worsened=sum(r["scores"][i]<r["scores"][j] for r in rows))
    k=1+int(np.argmax(point[1:]))
    selected=ARMS[k] if point[k]>=point[0]+.01-1e-12 else None
    league.write_locked(OUT/"selection.json",dict(selected=selected,order=ARMS,scores=dict(zip(ARMS,point.tolist(),strict=True)),
                        paired=metrics,by_opponent=by,fixtures=rows))
    print("weighted scores",point,"promoted",selected,flush=True)


def version(arm,seed):
    refs=[OUT/"learners-lock.json",OUT/"selection.json",fit.path(arm,seed)]
    dest=OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(dest,{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    return dest


def benchmark(job):
    arm,task=job
    if arm=="parent":
        return s.old.base.labels.inc.ev.play(job)
    def factory(mode,seed,own,foe,role,checkpoint=None):
        if role=="candidate":
            return policy(seed,arm,own,foe,{})
        return data.context.ORIGINAL(mode,seed,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):
        league.play(task)


def screen(jobs):
    gate=s.old.exp.games.gate
    arm=data.read(OUT/"selection.json")["selected"]
    with patch.object(gate,"OUT",OUT),patch.object(gate,"ARM",arm),patch.object(gate,"version",version),patch.object(gate,"play",benchmark):
        gate.screen(jobs)
    if arm:
        delta=league_eval.compare(league_eval.label(s.PARENT),league_eval.label(arm),"screen",list(data.SEEDS))
        league.write_locked(OUT/"against-current.json",delta)


def report():
    states={k:int((RUN/f"{k}.status").read_text()) for k in ("lock","roots","end","fit","baseline","learners","select","screen")}
    assert not any(states.values())
    roots=data.read(OUT/"boards.json")
    branch=data.read(OUT/"branches.json")["results"]
    v=data.read(OUT/"verified.json")
    sel=data.read(OUT/"selection.json")
    natural=data.read(OUT/"returns.json")["actual_battles"]
    lines=["# PPO learns which searched joint move to execute","",
      f"The 65.94% player generated all openings and continued every terminal branch. Each arm trained on 160 positions from the same champion games and 1,920 terminal outcomes. The separate 48 validation matchups supply six draws per move. Shared positions were reused, for {natural:,} actual terminal games across fitting and validation.","",
      "| Player | Weighted full-game score on 128 games | Change vs incumbent, points [paired 95%] | Actual overrides / eligible turns |",
      "|---|---:|---:|---:|"]
    def ci(x,key):
        lo,hi=x["interval"]
        return f"{100*x[key]:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
    for i,(a,title) in enumerate(zip(ARMS,TITLES,strict=True)):
        rr=[r["audit"][i] for r in sel["fixtures"]]
        counts=f"{sum(t.get('changed',0) for t in rr)} / {sum(t.get('eligible',0) for t in rr)}" if i else "Reference"
        d=ci(sel["paired"][a+"/"+s.PARENT],"delta") if i else "Reference"
        lines.append(f"| {title} | {sel['scores'][a]:.2%} | {d} | {counts} |")
    d=sel["paired"][s.TARGETED+"/"+s.UNIFORM]
    lines+=["",f"Targeted minus uniform training changed weighted full-game score by {ci(d,'delta')} points. It improved {d['improved']} fixtures and worsened {d['worsened']}.","",
          "| Held-out champion boards | Uniform PPO vs incumbent | Targeted PPO vs incumbent | Targeted minus uniform | Choose on three terminal draws, score on the other three |",
          "|---|---:|---:|---:|---:|"]
    for kind in fit.KINDS:
        lines.append("| "+kind+" | "+" | ".join(ci(branch[kind][k],"mean") for k in ("uniform","targeted","targeted_minus_uniform","split_gain"))+" |")
    for held,title in ((False,"fitting"),(True,"validation")):
        part=[r for r in roots if r["validation"]==held]
        counts=[sum(r["picks"][k]["reversal"]>.005 for r in part) for k in fit.KINDS]
        overlap=sum(r["picks"]["uniform"]["request"]==r["picks"]["targeted"]["request"] for r in part)
        lines+=["",f"On {len(part)} {title} games, uniform sampling found {counts[0]} qualifying partner reversals and targeted sampling found {counts[1]}. The two arms chose the same turn in {overlap} games."]
    if v["screen"]:
        d=data.read(OUT/"against-current.json")
        lo,hi=d["paired_95_ci"]
        sc=v["screen"]
        lines+=["",f"The promoted policy scored {sc['weighted_score']:.2%} over 640 frozen games, with {sc['wins']} wins and {sc['draws']} draws. Its difference from the 65.94% incumbent was {100*d['weighted_delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]."]
    else:
        lines+=["","Neither challenger met the one-point full-game promotion threshold."]
    if v["confirmation"]:
        lines+=["",f"The independent 1,280-game confirmation scored {v['confirmation']['weighted_score']:.2%}."]
    lines+=["","[Protocol](protocol.md) · [Exact full-game teams and lineups](team-matrix.md) · [Training matchups, actions and fours](boards.json) · [Full-game outcomes and paired intervals](selection.json) · [League verification](verified.json)"]
    (OUT/"README.md").write_text("\n".join(lines)+"\n")
    matrix=["# Team matrix for the final-choice PPO experiment","","The first two digits identify the leads and the final two identify the reserves in six-mon roster order. Each policy plays both directions with identical previews, seats and battle random seeds.","","| Checkpoint | Opponent | Rosters A ↔ B | A's game, our four / their four | B's game, our four / their four | Seats and RNG |","|---:|---|---|---|---|---|"]
    for i in range(64):
        a,b=sorted((r for r in sel["fixtures"] if r["index"]==i),key=lambda v:v["direction"])
        matrix.append(f"| {a['seed']} | {a['op']} | {Path(a['own']).stem} ↔ {Path(a['foe']).stem} | {a['lineup']} / {a['opp_lineup']} | {b['lineup']} / {b['opp_lineup']} | {a['seat']} {a['sim']} / {b['seat']} {b['sim']} |")
    matrix+=["","| Team | 1 | 2 | 3 | 4 | 5 | 6 |","|---|---|---|---|---|---|---|"]
    for t in sorted({r[k] for r in sel["fixtures"] for k in ("own","foe")}):
        matrix.append("| "+" | ".join([Path(t).stem,*names(t)])+" |")
    matrix+=["","[All training and validation matchups and selected fours](boards.json) · [Frozen league assignments](../sketch5-mb-contextual-reply-learning/team-matrices.json)"]
    (OUT/"team-matrix.md").write_text("\n".join(matrix)+"\n")
    league.write_locked(OUT/"audit.json",dict(stages=states,terminal=natural,fixtures=128,seeds=list(data.SEEDS),models=8))
    print("\n".join(lines[:12]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("baseline","learners","select","screen","report"))
    p.add_argument("--jobs",type=int,default=36)
    a=p.parse_args()
    data.init()
    if a.stage=="baseline":games((s.PARENT,),a.jobs)
    elif a.stage=="learners":games(fit.ARMS,a.jobs)
    elif a.stage=="select":select()
    elif a.stage=="screen":screen(a.jobs)
    else:report()

