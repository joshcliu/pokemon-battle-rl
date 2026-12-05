"""Play the shared PPO scorer with only its public or its transformer correction."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import eval_mb_actor_first_joint_ppo as comparison
import eval_mb_onpolicy_final_critic as reference
import eval_mb_competitive_final_ppo as panel

parent,data,league=reference.study,reference.data,reference.league
s=parent.s
NAME="sketch5-mb-final-actor-components"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
BASE,FULL=parent.BASE,parent.ARMS[1]
PUBLIC,TRANSFORMER="onlypublicfinalppo","onlytransformerfinalppo"
ARMS=(BASE,FULL,PUBLIC,TRANSFORMER)


def path(r,arm):
    if arm in (BASE,FULL):return reference.path(r,arm)
    return RUN/"games"/arm/f"{r['index']}-{r['direction']}.json"


def policy(seed,arm,own,foe,audit):
    if arm in (BASE,FULL):return parent.policy(seed,arm,3,own,foe,audit)
    model=parent.frozen(seed,FULL,parent.UPDATES)
    def score(frames,shared):
        features=torch.from_numpy(np.stack([x["public"] for x in frames]))
        offset=model.public(5*(features-features[:,:1])).squeeze(-1)
        if arm==PUBLIC:
            initial=torch.from_numpy(np.stack([x["start"] for x in frames]))
            return (initial+offset).log_softmax(1),torch.zeros(len(frames))
        probs,value=model(frames,True)
        return (probs-offset).log_softmax(1),value
    with patch.object(parent,"frozen",lambda *args:score):
        return parent.policy(seed,FULL,3,own,foe,audit)


def game(job):
    runner=s.old.exp.games
    with patch.object(runner,"RUN",RUN),patch.object(runner,"policy",policy):runner.game(job)


def games(jobs):
    refs=[Path(__file__),OUT/"protocol.md",reference.OUT/"actor-components.json",reference.OUT/"selection.json",
          *[parent.ckpt(seed,FULL,3) for seed in data.SEEDS]]
    matrix=data.read(reference.OUT/"inputs.json")["matrix"]
    league.write_locked(OUT/"inputs.json",dict(matrix=matrix,hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs}))
    todo=[(r,a) for r in matrix for a in ARMS[2:] if not path(r,a).exists()]
    order=np.random.default_rng(981433).permutation(len(todo))
    s.old.exp.pool(game,[todo[i] for i in order],jobs)


def select():
    with patch.object(comparison,"OUT",OUT),patch.object(comparison,"path",path),patch.object(comparison,"ARMS",ARMS):
        comparison.select()


def version(arm,seed):
    files=[OUT/"inputs.json",OUT/"selection.json",parent.ckpt(seed,FULL,3)]
    dest=OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(dest,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files})
    return dest


def benchmark(job):
    arm,t=job
    if arm=="parent":return s.old.base.labels.inc.ev.play(job)
    def factory(mode,seed,own,foe,role,checkpoint=None):
        if role=="candidate":return policy(seed,arm,own,foe,{})
        return data.context.ORIGINAL(mode,seed,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):league.play(t)


def screen(jobs):
    with patch.object(panel,"OUT",OUT),patch.object(panel,"version",version),patch.object(panel,"benchmark",benchmark):panel.screen(jobs)
    arm=data.read(OUT/"selection.json")["selected"]
    if arm:
        e=panel.league_eval
        league.write_locked(OUT/"against-slot-average.json",e.compare(e.label(BASE),e.label(arm),"screen",list(data.SEEDS)))


def report():
    stages={k:int((RUN/f"{k}.status").read_text()) for k in ("games","select","screen")}
    assert not any(stages.values())
    r=data.read(OUT/"selection.json")
    v=data.read(OUT/"verified.json")
    # Same reciprocal-pair bootstrap as the primary contrasts; the interaction is both minus each separate effect.
    vec=np.array([1,1,-1,-1])
    rng=np.random.default_rng(714296)
    point=0.;boot=np.zeros(24000)
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        grp=[g for g in r["fixtures"] if g["op"]==op]
        z=np.array([np.mean([g["scores"] for g in grp if g["index"]==i],axis=0)@vec for i in sorted({g["index"] for g in grp})])
        point+=w*z.mean()
        boot+=w*z[rng.integers(len(z),size=(len(boot),len(z)))].mean(1)
    lo,hi=np.quantile(boot,[.025,.975])
    league.write_locked(OUT/"audit.json",dict(stages=stages,interaction=point,interval=[lo,hi]))
    md=["# Isolating the two corrections learned by the joint PPO actor","",
        "All four players retain the slot-averaged transformers that propose moves. This test changes the correction to the final simulated score for the three eligible orders. Each player used the same native four Pokémon in each of 128 full games.","",
        "| Final scorer | Weighted full-game score | Change vs both corrections, points [95%] |","|---|---:|---:|"]
    for i,(a,title) in enumerate(zip(ARMS,("Initial simulated values","Public and transformer corrections","Public ten-feature correction only","Transformer correction only"),strict=True)):
        change="—"
        if i>=2:
            d=r["paired"][a+"/"+FULL]
            low,high=d["interval"]
            change=f"{100*d['delta']:+.2f} [{100*low:+.2f}, {100*high:+.2f}]"
        md.append(f"| {title} | {r['scores'][a]:.2%} | {change} |")
    md+=["",f"The interaction between the two trained corrections was {100*point:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]."]
    if v["screen"]:
        d=data.read(OUT/"against-slot-average.json");l,h=d["paired_95_ci"]
        md+=["",f"The promoted scorer achieved {v['screen']['weighted_score']:.2%} in 640 frozen league games. Its paired change from the 66.79% baseline was {100*d['weighted_delta']:+.2f} points [{100*l:+.2f}, {100*h:+.2f}]."]
    else:md+=["","Neither isolated scorer gained the one point required over both controls."]
    if v["confirmation"]:md+=["",f"The independent 1,280-game confirmation scored {v['confirmation']['weighted_score']:.2%}."]
    md+=["","[Protocol](protocol.md) · [Fixed-board comparison](../sketch5-mb-onpolicy-final-critic/actor-components.md) · [Full games, lineups and teams](selection.json) · [Team matrix](../sketch5-mb-onpolicy-final-critic/team-matrix.md) · [League verification](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    print("\n".join(md[:13]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("games","select","screen","report"))
    p.add_argument("--jobs",type=int,default=40)
    args=p.parse_args()
    data.init()
    if args.stage=="games":games(args.jobs)
    elif args.stage=="select":select()
    elif args.stage=="screen":screen(args.jobs)
    else:report()

