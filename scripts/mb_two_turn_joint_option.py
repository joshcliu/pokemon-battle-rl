"""Measure terminal credit for a two-turn feedback policy on matched native boards."""
import argparse
import struct
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_terminal_override as original

s,data,league,parent=original.s,original.data,original.league,original.parent
NAME="sketch5-mb-two-turn-joint-option"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME


def lock():
    files=[Path(__file__),OUT/"protocol.md",original.OUT/"boards.json",original.OUT/"returns.json",
           league.OUT/"weights.json",*[parent.ckpt(k,original.PPO,3) for k in data.SEEDS]]
    league.write_locked(OUT/"inputs.json",dict(hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files}))


def path(i,d):return RUN/"terminal"/f"{i}-{d}.json"


def play(job):
    r,d=job
    i=r["index"]
    dest=path(i,d)
    if dest.exists():return
    b=data.load_gzip(original.rootfile(i))["board"]
    with patch.object(data.old.probe,"RUN",s.RUN):
        m=data.old.probe.branch_match()
    m.opponent=s.players()[1]
    league.league_opponent(m,r["op"],r["own"],r["foe"])
    ref=parent.policy(r["seed"],original.FIXED,3,r["own"],r["foe"],{})
    audit={}
    actor=parent.policy(r["seed"],original.PPO,3,r["own"],r["foe"],audit)
    m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
    assert (m.lineup,m.opponent.lineup)==(r["lineup"],r["opp_lineup"])
    for t in b["prefix"]:m.battle.step(t["choices"])
    assert m.battle.turn==b["turn"] and data.old.digest(m.obs())==b["digest"]
    m.requests=len(b["prefix"])
    first=actor(m,m.view,data.batch_obs(m.obs()))
    assert np.array_equal(first,b["actions"][1])
    key=s.digest("override-draw",i,b["request"],d)
    m.battle._call(dict(op="reseed",seed=list(struct.unpack("<4H",key[:8]))))
    rng=int.from_bytes(key[8:12],"little")
    torch.manual_seed(rng)
    m.opponent.generator.manual_seed(rng)
    done,reward=m.step(first)
    requests=0
    changes=audit.get("changed",0)
    while not done:
        ongoing=m.battle.turn<=b["turn"]+1
        chooser=actor if ongoing else ref
        requests+=int(ongoing)
        done,reward=m.step(chooser(m,m.view,data.batch_obs(m.obs())))
    archived=data.read(original.endfile(i,d))
    assert archived["digest"]==b["digest"] and archived["draw"]==d
    score=(1+reward)/2
    extra=audit.get("changed",0)-changes
    # Identical executed joint orders and identical RNG must lead to the archived single-step outcome.
    if extra==0:assert score==archived["scores"][1],(i,d,requests,score,archived["scores"])
    league.write_locked(dest,dict(index=i,draw=d,scores=[*archived["scores"],score],subsequent_requests=requests,
                                  extra_changes=extra,digest=b["digest"]))


def collect(jobs):
    boards=[r for r in data.read(original.OUT/"boards.json") if r["board"]]
    todo=[(r,d) for r in boards for d in range(8 if r["validation"] else 4) if not path(r["index"],d).exists()]
    perm=np.random.default_rng(741620).permutation(len(todo))
    s.old.exp.pool(play,[todo[i] for i in perm],jobs)
    packets=[data.read(path(r["index"],d)) for r in boards for d in range(8 if r["validation"] else 4)]
    assert len(packets)==len(data.read(original.OUT/"returns.json")["rows"])
    league.write_locked(OUT/"returns.json",packets)


def report():
    assert int((RUN/"collect.status").read_text())==0
    games=data.read(OUT/"returns.json")
    rows=[r for r in data.read(original.OUT/"boards.json") if r["board"] and r["validation"]]
    lookup={(r["index"],r["draw"]):r for r in games}
    metrics=[]
    for r in rows:
        q=np.array([lookup[r["index"],d]["scores"] for d in range(8)])
        h=[q[:4].mean(0),q[4:].mean(0)]
        effects=[q[:,1].mean()-q[:,0].mean(),q[:,2].mean()-q[:,0].mean()]
        for choices in (2,3):
            effects.append(np.mean([h[1-i][int(h[i][:choices].argmax())]-h[1-i][0] for i in range(2)]))
        effects.append(effects[3]-effects[2])
        metrics.append(effects)
    metrics=np.array(metrics)
    point=np.zeros(5);boot=np.zeros((24000,5))
    rng=np.random.default_rng(178069)
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        x=metrics[[r["op"]==op for r in rows]]
        point+=w*x.mean(0)
        boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    ci=np.quantile(boot,[.025,.975],axis=0).T
    promote=bool(point[3]>.02 and ci[3,0]>0 and point[4]>0)
    counts=dict(continued=sum(g["subsequent_requests"]>0 for g in games),changed=sum(g["extra_changes"]>0 for g in games),
                scores_changed=sum(g["scores"][1]!=g["scores"][2] for g in games))
    league.write_locked(OUT/"decision.json",dict(advance=promote,change=point.tolist(),ci=ci.tolist(),counts=counts,new_battles=len(games),held_boards=len(rows)))
    md=["# Does joint PPO need credit over two turns?","",
        f"On {len(games):,} paired native continuations, PPO had another request inside its control window {counts['continued']:,} times and changed an additional joint order {counts['changed']:,} times. That changed the final result relative to the one-order intervention on {counts['scores_changed']} draws. Every matched trajectory with identical subsequent commands reproduced the original outcome.","",
        "| Held-board rule | Change in win score, points [paired 95%] |","|---|---:|"]
    for i,title in enumerate(("Always play one PPO order vs search","Always play the two-turn option vs search","Best of search and one PPO order vs search, independent draws","Best of search, one PPO order and the two-turn option vs search, independent draws","Extra advantage from offering the two-turn option")):
        md.append(f"| {title} | {100*point[i]:+.2f} [{100*ci[i,0]:+.2f}, {100*ci[i,1]:+.2f}] |")
    md+=["",f"The prespecified decision to train the three-choice actor is **{'advance' if promote else 'stop'}**. These estimates come from a single matched state per game across 59 held boards.","",
         "[Protocol](protocol.md) · [Per-draw outcomes](returns.json) · [Each roster, board, command and lineup](../sketch5-mb-terminal-override/boards.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("lock","collect","report"))
    p.add_argument("--jobs",type=int,default=40)
    a=p.parse_args()
    data.init();RUN.mkdir(parents=True,exist_ok=True)
    if a.stage=="lock":lock()
    elif a.stage=="collect":collect(a.jobs)
    else:report()

