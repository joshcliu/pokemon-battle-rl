"""Evaluate a legal public reserve posterior while the PPO battle player and preview stay fixed."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_hidden_reserve_belief as s
import eval_mb_competitive_final_ppo as prior

data,league,OUT,RUN=s.data,s.league,s.OUT,s.RUN
BASE=s.parent.PARENT


def with_posterior(seed,own,foe,base,audit):
    public,prior0=s.parent.ei.public_info(own,foe,seed)
    if any(s.to_id_str(ability)=="illusion" for _,ability,_,_ in public):
        return base()
    learned=s.table(own,public,prior0)["posterior"]
    forecast=OUT/"public-forecast.json"
    mix=data.read(forecast if forecast.exists() else OUT/"forecast.json")["mix"]
    choose=base()
    lead=None
    def act(match,view,raw):
        nonlocal lead
        if lead is None and view.turn==1 and all(view.opponent_active_pokemon):
            lead=s.key(s.belief.index_name(m,prior0["profiles"][0]) for m in view.opponent_active_pokemon)
        def posterior(pos,enemies,profiles,prior):
            choices,prob=s.ORIGINAL(pos,enemies,profiles,prior)
            if lead not in learned or len(choices)<=1:
                return choices,prob
            names={m.name:s.belief.index_name(m,profiles) for m in enemies}
            known={names[m.name] for m in enemies if m.revealed}
            known.update(names[m["name"]] for m in pos["foe"] if m)
            opening=set(lead.split("|"))
            four=[known|{names[n] for n in opt} for opt in choices]
            if not all(len(g)==4 and opening<=g for g in four):
                return choices,prob
            exact=np.array([learned[lead][s.key(g-opening)] for g in four])
            if exact.sum()<=0:
                return choices,prob
            exact/=exact.sum()
            out=(1-mix)*prob+mix*exact
            assert abs(out.sum()-1)<1e-7 and np.isfinite(out).all()
            audit["posterior_calls"]=audit.get("posterior_calls",0)+1
            audit["tv_sum"]=audit.get("tv_sum",0.)+float(abs(out-prob).sum()/2)
            return choices,out
        with patch.object(s.belief,"possible_bench",posterior):
            return choose(match,view,raw)
    return act


def policy(seed,arm,own,foe,audit):
    make=lambda:s.parent.original.policy(seed,BASE,own,foe,audit)
    return with_posterior(seed,own,foe,make,audit) if arm==s.ARM else make()


def path(row):
    return RUN/"games"/s.ARM/f"{row['index']}-{row['direction']}.json"


def game(t):
    with patch.object(s.parent.old.exp.games,"RUN",RUN),patch.object(s.parent.old.exp.games,"policy",policy):
        s.parent.old.exp.games.game(t)


def select(jobs):
    pred=data.read(OUT/"forecast.json")
    if not pred["passed"]:
        league.write_locked(OUT/"selection.json",dict(played=False,selected=None))
        return
    refs=[Path(__file__),OUT/"inputs.json",OUT/"forecast.json",s.parent.OUT/"baseline-lock-v2.json"]
    league.write_locked(OUT/"game-lock.json",{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    fixtures=data.read(OUT/"inputs.json")["matrix"]
    todo=[(r,s.ARM) for r in fixtures if not path(r).exists()]
    s.parent.old.exp.pool(game,todo,jobs)
    rows=[]
    for r in fixtures:
        a,b=data.read(prior.path(r,BASE)),data.read(path(r))
        assert all(a[k]==b[k] for k in (*r,"lineup","opp_lineup"))
        rows.append(dict(**r,lineup=a["lineup"],opp_lineup=a["opp_lineup"],scores=[a["score"],b["score"]],
                    digests=[a["digest"],b["digest"]],audit=b["audit"]))
    pt=np.zeros(2)
    boot=np.zeros((24000,2))
    rng=np.random.default_rng(803815)
    by={}
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        group=[r for r in rows if r["op"]==op]
        pairs=[]
        for i in sorted({r["index"] for r in group}):
            a,b=sorted((r for r in group if r["index"]==i),key=lambda v:v["direction"])
            assert (a["own"],a["foe"])==(b["foe"],b["own"])
            pairs.append(np.mean([a["scores"],b["scores"]],0))
        x=np.array(pairs)
        by[op]=x.mean(0).tolist()
        pt+=w*x.mean(0)
        boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    gain=pt[1]-pt[0]
    chosen=s.ARM if gain>=.01-1e-12 else None
    league.write_locked(OUT/"selection.json",dict(played=True,selected=chosen,scores={BASE:pt[0],s.ARM:pt[1]},
       delta=gain,interval=np.quantile(boot[:,1]-boot[:,0],[.025,.975]).tolist(),by_opponent=by,fixtures=rows))
    print("full-game selection",pt,chosen,flush=True)


def version(arm,seed):
    files=[OUT/"game-lock.json",OUT/"selection.json",OUT/"forecast.json"]
    dest=OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(dest,{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files})
    return dest


def benchmark(job):
    arm,task=job
    if arm=="parent":return s.parent.old.base.labels.inc.ev.play(job)
    def factory(mode,seed,own,foe,role,checkpoint=None):
        if role=="candidate":return policy(seed,arm,own,foe,{})
        return data.context.ORIGINAL(mode,seed,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):
        league.play(task)


def screen(jobs):
    gate=s.parent.old.exp.games.gate
    with patch.object(gate,"OUT",OUT),patch.object(gate,"ARM",s.ARM),patch.object(gate,"version",version),patch.object(gate,"play",benchmark):
        gate.screen(jobs)
    if data.read(OUT/"verified.json")["screen"]:
        comp=prior.league_eval
        delta=comp.compare(comp.label(BASE),comp.label(s.ARM),"screen",list(data.SEEDS))
        league.write_locked(OUT/"against-current.json",delta)


def report():
    states={k:int((RUN/f"{k}.status").read_text()) for k in ("forecast","select","screen")}
    assert not any(states.values())
    f=data.read(OUT/"forecast.json")
    panel=data.read(OUT/"selection.json")
    v=data.read(OUT/"verified.json")
    lines=["# Predict the opposing reserves after seeing the leads","",
      f"The mixture fitted on 160 champion games used {f['mix']:.0%} conditional BC probability. Evaluation used the actual native fours from 48 separate team matchups. The picker enumerated legal ordered switches for four synthetic spread profiles and three public roster rotations per profile.","",
      "| Public information | Original log loss | New log loss | Difference [paired 95%] | Original exact pair | New exact pair |","|---|---:|---:|---:|---:|---:|"]
    for key,title in (("opening","Opening leads"),("later","Same leads still the only known brings on a later turn")):
        a,b,c,d=f["held"][key]["scores"]
        lo,hi=f["held"][key]["intervals"][0]
        lines.append(f"| {title} | {a:.3f} | {b:.3f} | {b-a:+.3f} [{lo:+.3f}, {hi:+.3f}] | {c:.2%} | {d:.2%} |")
    if panel["played"]:
        lo,hi=panel["interval"]
        lines+=["",f"On 128 complete games the existing PPO player scored {panel['scores'][BASE]:.2%} and the new posterior scored {panel['scores'][s.ARM]:.2%}. The paired difference was {100*panel['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}].","",
                "[All public matchup assignments and submitted fours](selection.json)"]
    else:
        lines+=["","The forecast missed its locked gate for fresh full games."]
    if v["screen"]:
        a=v["screen"]
        lines+=["",f"The 640-game frozen league score was {a['weighted_score']:.2%}."]
    if v["confirmation"]:lines+=["",f"Independent confirmation scored {v['confirmation']['weighted_score']:.2%} in 1,280 games."]
    lines+=["","[Protocol](protocol.md) · [Every logged lead, back pair and probability](forecast.json) · [Exact full-game team schedule](inputs.json) · [League verification](verified.json)"]
    (OUT/"README.md").write_text("\n".join(lines)+"\n")
    league.write_locked(OUT/"audit.json",states)
    print("\n".join(lines[:10]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("select","screen","report"))
    p.add_argument("--jobs",type=int,default=20)
    a=p.parse_args()
    data.init()
    if a.stage=="select":select(a.jobs)
    elif a.stage=="screen":screen(a.jobs)
    else:report()

