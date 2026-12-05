"""Test breadth and partner dependence with full games on reciprocal roster pairs."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import train_mb_wide_partner_credit as train
import eval_mb_belief_action_ppo as stats

study,exp,data,league=train.study,train.exp,train.data,train.league
ARMS=("incumbent",*study.ARMS)
NAMES=("Incumbent","128 boards, additive","128 boards, partner interaction","512 boards, additive","512 boards, partner interaction")


def policy(seed,arm,own,foe,audit):
    parent=study.inc.policy(seed,own,foe,"modalreply")
    if arm=="incumbent":return parent
    m=train.model(arm,seed);joint=arm.endswith("joint")
    @torch.no_grad()
    def act(match,view,raw):
        def select(*args):
            res,record=study.search.capture(*args)
            if record is None:return res
            audit["searched"]=audit.get("searched",0)+1
            actions,base=record["actions"],np.asarray(record["base"])
            options=study.cross.alternatives(actions,base,actions.index(res["action"]))
            if not options:return res
            audit["eligible"]=audit.get("eligible",0)+1
            _,idx=max(options,key=lambda x:x[0])
            cells=[actions[k] for k in idx];assert cells[0]==res["action"]
            if not m["strength"]:return res
            b=dict(orders=[league.text_choice(view,a).removeprefix("/choose ") for a in cells],
                embeddings={seed:study.cross.embedding.semantic(seed,raw,cells)},scores=base[idx],world_features=record["features"][idx])
            x=train.design(b,seed,joint)
            k=train.choose(x,(b["scores"]-b["scores"].max())/train.TEMP,m["coef"],m["strength"])
            if k:
                audit["changed"]=audit.get("changed",0)+1
                if "first_change" not in audit:
                    audit["first_change"]=dict(turn=match.battle.turn,old=b["orders"][0],new=b["orders"][k])
            return dict(res,action=cells[k])
        with patch.object(league,"plan",select):return parent(match,view,raw)
    return act


def path(r,a):return study.RUN/"games"/a/f"{r['index']}-{r['direction']}.json"


def game(t):
    with patch.object(exp.games,"RUN",study.RUN),patch.object(exp.games,"policy",policy):
        exp.games.game(t)


def play_games(arms,jobs):
    refs=[Path(__file__),Path(train.__file__),study.OUT/"inputs.json"]
    if arms!=("incumbent",):
        refs.extend(study.OUT/"models"/f"{a}-{s}.json" for a in arms for s in data.SEEDS)
        refs.extend([study.OUT/"fit-inputs.json",study.OUT/"branches.json"])
    league.write_locked(study.OUT/("incumbent-lock.json" if arms==("incumbent",) else "checkpoints.json"),
                        {str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    tasks=[(r,a) for r in data.read(study.OUT/"inputs.json")["matrix"] for a in arms if not path(r,a).exists()]
    rng=np.random.default_rng(42910813)
    exp.pool(game,[tasks[i] for i in rng.permutation(len(tasks))],jobs)


def select():
    rows=[]
    for r in data.read(study.OUT/"inputs.json")["matrix"]:
        g=[data.read(path(r,a)) for a in ARMS];old=g[0]
        assert all(all(z[k]==old[k] for k in (*r,"lineup","opp_lineup")) for z in g)
        rows.append(dict(**r,lineup=old["lineup"],opp_lineup=old["opp_lineup"],scores=[z["score"] for z in g],
                         digests=[z["digest"] for z in g],decisions=[z["audit"] for z in g]))
    by_op={};by_seed={s:np.zeros(5) for s in data.SEEDS}
    weights=data.read(league.OUT/"weights.json")["weights"]
    avg=np.zeros(5);boot=np.zeros((24000,5));rng=np.random.default_rng(26097511)
    for op,w in weights.items():
        group=[r for r in rows if r["op"]==op]
        ids=sorted({r["index"] for r in group})
        pairs=np.array([np.mean([r["scores"] for r in group if r["index"]==i],0) for i in ids])
        by_op[op]=pairs.mean(0).tolist();avg+=w*pairs.mean(0)
        boot+=w*pairs[rng.integers(len(ids),size=(len(boot),len(ids)))].mean(1)
        for s in data.SEEDS:by_seed[s]+=w*np.mean([r["scores"] for r in group if r["seed"]==s],0)
    np.testing.assert_allclose(np.mean(list(by_seed.values()),0),avg)
    comp={}
    for i,j,k in [(i,0,ARMS[i]) for i in range(1,5)]+[(2,1,"partner_deep"),(4,3,"partner_wide"),(3,1,"coverage_additive"),(4,2,"coverage_joint")]:
        comp[k]=stats.contrast(boot,avg,i,j)
        comp[k].update(improved=sum(r["scores"][i]>r["scores"][j] for r in rows),worsened=sum(r["scores"][i]<r["scores"][j] for r in rows))
    best=int(avg[1:].argmax())+1;selected=ARMS[best] if avg[best]-avg[0]>=.01-1e-12 else None
    league.write_locked(study.OUT/"selection.json",dict(selected=selected,order=ARMS,scores=dict(zip(ARMS,avg.tolist())),
               paired=comp,by_opponent=by_op,by_seed={s:v.tolist() for s,v in by_seed.items()},fixtures=rows))
    print(dict(zip(ARMS,avg.tolist())),selected,flush=True)


def version(arm,seed):
    files=[study.OUT/"checkpoints.json",study.OUT/"selection.json",study.OUT/"models"/f"{arm}-{seed}.json"]
    dest=study.OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(dest,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files})
    return dest


def league_game(t):
    arm,task=t
    if arm=="parent":return study.inc.ev.play(t)
    def factory(mode,s,own,foe,role,checkpoint=None):
        if role=="candidate":return policy(s,arm,own,foe,{})
        return data.context.ORIGINAL(mode,s,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):league.play(task)


def screen(jobs):
    selected=data.read(study.OUT/"selection.json")["selected"]
    g=exp.games.gate
    with patch.object(g,"OUT",study.OUT),patch.object(g,"ARM",selected),patch.object(g,"version",version),patch.object(g,"play",league_game):
        g.screen(jobs)


def report():
    stages=("lock","roots","endings","collection","fit","original_games","challenger_games","select","screen")
    statuses={k:int((study.RUN/f"{k}.status").read_text()) for k in stages}
    assert not any(statuses.values())
    s=data.read(study.OUT/"selection.json");v=data.read(study.OUT/"verified.json");b=data.read(study.OUT/"boards.json")
    y=data.read(study.OUT/"outcomes.json");held=data.read(study.OUT/"branches.json")["metrics"]
    gains=s["paired"]
    lines=["# Does covering more battles teach better partner-dependent moves?", "",
        f"The incumbent played {b['attempted']} fresh opening fixtures to obtain one distinct eligible board from each of 512 battles, 256 per champion. The two training budgets each used 4,096 terminal outcomes. Broad training used two matched draws for each of four legal commands on 512 boards. Deep training used eight draws per command on a nested set of 128 boards. Reusing common draws required {y['terminal']:,} actual completed continuations. In {y['discriminating_draws']:,} of 1,792 matched draws, at least one command produced a different final score.","",
        "| Challenger | Weighted win rate, 128 full games | Change vs incumbent, points [paired 95%] | Greedy branch gain, 64 boards | Changed / eligible search decisions |",
        "|---|---:|---:|---:|---:|"]
    for i,(a,name) in enumerate(zip(ARMS,NAMES,strict=True)):
        if i:
            d=gains[a];lo,hi=d["interval"];diff=f"{100*d['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
            h=f"{100*held[a]['mean']:+.2f} pp"
            changed=sum(r["decisions"][i].get("changed",0) for r in s["fixtures"])
            eligible=sum(r["decisions"][i].get("eligible",0) for r in s["fixtures"])
            count=f"{changed} / {eligible}"
        else:diff=h=count="Reference"
        lines.append(f"| {name} | {s['scores'][a]:.2%} | {diff} | {h} | {count} |")
    for k,title in (("coverage_joint","Broader coverage for the joint head"),("partner_wide","Adding the partner interaction at broad coverage")):
        d=gains[k];lo,hi=d["interval"]
        lines+=["",f"{title} changed the paired weighted score by {100*d['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]."]
    if v["screen"]:
        score=v["screen"];d=score["against_incumbent"];lo,hi=d["paired_95_ci"]
        lines+=["",f"The selected arm, {s['selected']}, scored {score['weighted_score']:.2%} in 640 frozen league games. The paired difference from the incumbent was {100*d['weighted_delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]."]
    else:lines+=["","No challenger reached the one-point promotion threshold."]
    if v["confirmation"]:lines+=["",f"The 1,280-game independent confirmation score was {v['confirmation']['weighted_score']:.2%}."]
    lines+=["","All policies used the same native BC fours, simulator seeds, seats, opponents and eight-candidate, eight-world, three-turn budget. Full-game intervals resample complete reciprocal pairs within opponent. The 16 reserve rosters were excluded throughout.","",
        "[Protocol](protocol.md) · [Training boards, fours and exact crossed commands](boards.json) · [Every matched terminal outcome](outcomes.json) · [Fresh full-game matrix](team-matrix.md) · [Paired scores and decided moves](selection.json) · [Frozen league verification](verified.json)"]
    (study.OUT/"README.md").write_text("\n".join(lines)+"\n")
    from report_mb_belief_team_matrix import names
    rows=s["fixtures"];teams=sorted({r[k] for r in rows for k in ("own","foe")})
    tab=["# Exact full-game teams and lineups","",f"The 64 reciprocal pairings cover {len(teams)} tournament rosters on 128 games per policy. Four digits identify the selected Pokémon by roster position, with the two leads first.","","| Checkpoint | Opponent | A ↔ B | A plays, fours A / B | B plays, fours B / A | Seat and simulator seed when A / B plays |","|---:|---|---|---|---|---|"]
    for j in range(64):
        a,c=sorted([r for r in rows if r["index"]==j],key=lambda r:r["direction"])
        tab.append(f"| {a['seed']} | {a['op']} | {Path(a['own']).stem} ↔ {Path(a['foe']).stem} | {a['lineup']} / {a['opp_lineup']} | {c['lineup']} / {c['opp_lineup']} | {a['seat']} {a['sim']} / {c['seat']} {c['sim']} |")
    tab+=["","| Roster | 1 | 2 | 3 | 4 | 5 | 6 |","|---|---|---|---|---|---|---|"]
    for t in teams:tab.append("| "+" | ".join([Path(t).stem,*names(t)])+" |")
    tab+=["","[Full fitting and evaluation schedules](inputs.json) · [Fitting lineups and turn numbers](boards.json) · [Frozen league matrix](../sketch5-mb-contextual-reply-learning/team-matrices.json)"]
    (study.OUT/"team-matrix.md").write_text("\n".join(tab)+"\n")
    league.write_locked(study.OUT/"audit.json",dict(stages=statuses,distinct_boards=len(b["rows"]),terminal=y["terminal"]))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("original_games","challenger_games","select","screen","report"));p.add_argument("--jobs",type=int,default=36)
    a=p.parse_args();data.init()
    if a.stage=="original_games":play_games(("incumbent",),a.jobs)
    elif a.stage=="challenger_games":play_games(study.ARMS,a.jobs)
    elif a.stage=="select":select()
    elif a.stage=="screen":screen(a.jobs)
    else:report()

