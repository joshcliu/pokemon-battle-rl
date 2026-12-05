"""Paired factorial for conditional allied moves and learned reserve choices in full games."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import train_mb_joint_payoff as moves
import train_mb_replacement_policy as reserves
import mb_partner_proposals as evaluation
from mb_context_credit_data import fixture

study=moves.study
data,league=study.data,study.league
NAME="sketch5-mb-payoff-and-replacement"
RUN,OUT=data.ROOT/"runs"/NAME,data.ROOT/"results"/NAME
ARM="payoffandreserve"
NAMES=("incumbent","battle","replacement","both")


def fixtures():
    excluded={tuple(sorted((r["own"],r["foe"]))) for r in data.fixture_bank()}
    excluded.update(tuple(sorted((r["own"],r["foe"]))) for r in data.old.pick_fixtures() if r["validation"])
    target=dict(zip(league.OPPONENTS,(16,16,16,40,40),strict=True))
    by={op:{s:[] for s in data.SEEDS} for op in league.OPPONENTS}
    for i in range(32000,120000,8):
        own,foe,_,op,s,_,held=fixture(i)
        if not held or len(by[op][s])==target[op]//4:continue
        pair=tuple(sorted((own,foe)))
        if pair in excluded:continue
        by[op][s].append((i,own,foe));excluded.add(pair)
        if sum(len(v) for group in by.values() for v in group.values())==128:break
    matrix=[]
    for op in league.OPPONENTS:
        for s in data.SEEDS:
            pairs=by[op][s];assert len(pairs)==target[op]//4
            for source,a,b in pairs:
                ix=len(matrix)//2
                for direction,(own,foe) in enumerate(((a,b),(b,a))):
                    matrix.append(dict(index=ix,direction=direction,source=source,op=op,seed=s,own=own,foe=foe,
                        seat=("p1","p2")[(ix+s+direction)%2],sim=1941090000+ix*37+direction))
    assert len(matrix)==256
    return matrix


def lock():
    files=[Path(__file__),OUT/"protocol.md",Path(moves.__file__),Path(reserves.__file__),
           study.OUT/"protocol.md",reserves.study.OUT/"protocol.md"]
    refs={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files}
    league.write_locked(OUT/"inputs.json",dict(matrix=fixtures(),files=refs))


def policy(name,s,own,foe,audit):
    parent=study.cross.incumbent.policy(s,own,foe,"modalreply")
    battle=moves.policy("payoffconditional",s,own,foe,audit[0]) if name in ("battle","both") else parent
    switch=reserves.policy("reservereturn",s,own,foe,audit[1]) if name in ("replacement","both") else parent
    return lambda m,v,raw:(switch if any(v.force_switch) else battle)(m,v,raw)


def path(r,name):return RUN/"games"/name/f"{r['index']}-{r['direction']}.json"


@torch.no_grad()
def trial(t):
    r,name=t;dest=path(r,name)
    if dest.exists():return
    audits=[dict(eligible=0,changed=0),dict(eligible=0,changed=0)]
    s,own,foe=r["seed"],r["own"],r["foe"]
    actor=policy(name,s,own,foe,audits);m=data.Match();league.league_opponent(m,r["op"],own,foe)
    m.reset(own,foe,r["sim"],r["seat"],preview="native")
    torch.manual_seed(r["sim"]+700000000)
    while True:
        done,reward=m.step(actor(m,m.view,data.batch_obs(m.obs())))
        if done:break
    league.write_locked(dest,dict(**r,arm=name,outcome=(1+reward)/2,lineup=m.lineup,opp_lineup=m.opponent.lineup,
        turns=m.battle.turn,audit=audits))


def select(jobs):
    refs=[OUT/"inputs.json",study.OUT/"fit-inputs.json",reserves.study.OUT/"fit-inputs.json",
          *[study.OUT/f"payoffconditional-{s}.json" for s in data.SEEDS],
          *[reserves.study.OUT/f"replacement-{s}.json" for s in data.SEEDS],
          *[study.cross.incumbent.OUT/"versions"/f"modalreply-{s}.json" for s in data.SEEDS]]
    league.write_locked(OUT/"model-lock.json",{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    matrix=data.read(OUT/"inputs.json")["matrix"]
    study.pool(trial,[(r,name) for r in matrix for name in NAMES if not path(r,name).exists()],jobs)
    rows=[]
    for r in matrix:
        games=[data.read(path(r,k)) for k in NAMES]
        assert all(all(g[k]==v for k,v in r.items()) for g in games)
        assert all((g["lineup"],g["opp_lineup"])==(games[0]["lineup"],games[0]["opp_lineup"]) for g in games)
        rows.append(dict(**r,lineup=games[0]["lineup"],opp_lineup=games[0]["opp_lineup"],scores=[g["outcome"] for g in games],
                         changes=[g["audit"] for g in games]))
    rng=np.random.default_rng(79225891);mean=np.zeros(4);boot=np.zeros((20000,4))
    weights=data.read(league.OUT/"weights.json")["weights"]
    by_op={}
    for op,w in weights.items():
        idx=sorted({r["index"] for r in rows if r["op"]==op})
        x=np.array([np.mean([r["scores"] for r in rows if r["index"]==i],axis=0) for i in idx])
        by_op[op]=x.mean(0).tolist()
        mean+=w*x.mean(0);boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    best=1 if mean[1]>=mean[2] else 2
    comp={}
    for k,c in (("battle",[-1,1,0,0]),("replacement",[-1,0,1,0]),("both",[-1,0,0,1]),
                ("both_minus_best_single",np.eye(4)[3]-np.eye(4)[best]),("interaction",[1,-1,-1,1])):
        comp[k]=dict(delta=mean@c,interval=np.quantile(boot@c,[.025,.975]).tolist())
    league.write_locked(OUT/"selection.json",dict(scores=dict(zip(NAMES,mean.tolist())),paired=comp,
                      selected=bool(comp["both"]["delta"]>=.01),by_opponent=by_op,fixtures=rows))
    print(mean,comp["both"],flush=True)


def version(arm,s):
    assert arm==ARM
    refs=[OUT/"model-lock.json",OUT/"selection.json"]
    path=OUT/"versions"/f"{arm}-{s}.json"
    league.write_locked(path,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    return path


def play(job):
    arm,t=job
    if arm=="parent":return study.cross.incumbent.ev.play(job)
    def build(mode,s,own,foe,role,checkpoint=None):
        if role!="candidate":return data.context.ORIGINAL(mode,s,own,foe,role,checkpoint)
        return policy("both",s,own,foe,[dict(eligible=0,changed=0),dict(eligible=0,changed=0)])
    with patch.object(league,"battle_policy",build):league.play(t)


def report():
    assert all(int((RUN/f"{s}.status").read_text())==0 for s in ("lock","select","screen"))
    r=data.read(OUT/"selection.json");v=data.read(OUT/"verified.json")
    md=["# Battle and replacement policies on fresh reciprocal matchups","",
        "All four policies played the same 256 full games, with 128 roster pairs in both directions, all five opponents and checkpoint seeds 2–5. The models and fixture schedule were fixed before their full-game comparison. Both sides chose their fours using native BC preview.",
        "","| Policy | Weighted win rate | Change from incumbent, points [paired 95%] |","|---|---:|---:|"]
    for key,title in zip(NAMES,("Incumbent","Reply-conditioned battle critic","Replacement critic","Both critics"),strict=True):
        d=r["paired"].get(key);effect="Reference" if d is None else f"{100*d['delta']:+.2f} [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}]"
        md.append(f"| {title} | {r['scores'][key]:.2%} | {effect} |")
    d=r["paired"]["interaction"]
    md+=["",f"The change for both together minus the sum of their separate changes was {100*d['delta']:+.2f} points [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}]."]
    if v["screen"]:md+=["",f"The combined policy scored {v['screen']['weighted_score']:.2%} on the frozen 640-game league."]
    else:md+=["","The combined policy did not gain the full point required to enter the frozen league."]
    if v["confirmation"]:md+=["",f"The independent 1,280-game confirmation score was {v['confirmation']['weighted_score']:.2%}."]
    md+=["","[Protocol](protocol.md) · [Exact validation rosters and seeds](inputs.json) · [Submitted fours and all paired outcomes](selection.json) · [Verified league result](verified.json) · [Frozen league matrix](../sketch5-mb-contextual-reply-learning/team-matrices.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("lock","select","screen","report"));p.add_argument("--jobs",type=int,default=30)
    a=p.parse_args();RUN.mkdir(parents=True,exist_ok=True);data.init()
    if a.stage=="lock":lock()
    elif a.stage=="select":select(a.jobs)
    elif a.stage=="report":report()
    else:
        with patch.object(evaluation,"OUT",OUT),patch.object(evaluation,"ARM",ARM),patch.object(evaluation,"play",play),patch.object(evaluation,"version",version):
            evaluation.screen(a.jobs)

