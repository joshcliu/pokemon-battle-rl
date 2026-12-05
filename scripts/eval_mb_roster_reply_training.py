"""Compare retraining the opponent forecaster against both frozen allied-policy controls."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import train_mb_roster_reply as train

games, data, league, OUT, RUN, ARM = train.games, train.data, train.league, train.OUT, train.RUN, train.ARM
exp=games.exp


def path(r):return RUN/"games"/ARM/f"{r['index']}-{r['direction']}.json"


def game(task):
    with patch.object(exp.games,"RUN",RUN),patch.object(exp.games,"policy",train.policy):
        exp.games.game(task)


def select(jobs):
    refs=[Path(__file__),Path(train.__file__),OUT/"fit-lock.json",games.OUT/"selection.json",
          *[train.model_path(s) for s in data.SEEDS]]
    league.write_locked(OUT/"game-lock.json",{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    matrix=data.read(games.study.OUT/"inputs.json")["matrix"]
    exp.pool(game,[(r,ARM) for r in matrix if not path(r).exists()],jobs)
    rows=[]
    for r in matrix:
        old=data.read(games.wide_eval.path(r,"incumbent"))
        fixed=data.read(games.path(r))
        new=data.read(path(r))
        assert all(x[k]==old[k] for x in (fixed,new) for k in (*r,"lineup","opp_lineup"))
        rows.append(dict(**r,lineup=old["lineup"],opp_lineup=old["opp_lineup"],scores=[x["score"] for x in (old,fixed,new)],
                         digests=[x["digest"] for x in (old,fixed,new)]))
    rng=np.random.default_rng(12986554)
    scores=np.zeros(3);draws=np.zeros((24000,3));by={}
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        g=[r for r in rows if r["op"]==op]
        pairs=np.array([np.mean([r["scores"] for r in g if r["index"]==i],0) for i in sorted({r["index"] for r in g})])
        by[op]=pairs.mean(0).tolist();scores+=w*pairs.mean(0)
        draws+=w*pairs[rng.integers(len(pairs),size=(len(draws),len(pairs)))].mean(1)
    compare=games.wide_eval.stats.contrast
    differences={ARM:compare(draws,scores,2,0),"refit_minus_frozen":compare(draws,scores,2,1)}
    names=("incumbent",games.ARM,ARM)
    league.write_locked(OUT/"selection.json",dict(selected=ARM if scores[2]-scores[:2].max()>=.01-1e-12 else None,
          scores=dict(zip(names,scores.tolist(),strict=True)),paired=differences,by_opponent=by,fixtures=rows))
    print(scores.tolist(),differences,flush=True)


def version(arm,seed):
    files=[OUT/"game-lock.json",OUT/"selection.json",train.model_path(seed)]
    p=OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(p,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files})
    return p


def league_game(task):
    arm,t=task
    if arm=="parent":return games.study.inc.ev.play(task)
    def factory(mode,s,own,foe,role,checkpoint=None):
        if role=="candidate":return train.policy(s,arm,own,foe,{})
        return data.context.ORIGINAL(mode,s,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):
        league.play(t)


def screen(jobs):
    gate=exp.games.gate
    with patch.object(gate,"OUT",OUT),patch.object(gate,"ARM",ARM),patch.object(gate,"version",version),patch.object(gate,"play",league_game):
        gate.screen(jobs)


def report():
    s=data.read(OUT/"selection.json");v=data.read(OUT/"verified.json")
    f=[data.read(OUT/f"forecast-{x}.json") for x in data.SEEDS]
    scores=s["scores"];delta=s["paired"]["refit_minus_frozen"]
    lo,hi=delta["interval"]
    metrics=lambda a,k:np.mean([x[a][k] for x in f])
    md=["# Should we retrain the joint reply model when we change the roster encoding?","",
        f"Each seed used the same {f[0]['fitting']:,} fitting decisions. The four checkpoints were tested on the same 996 roster-disjoint decisions, then played from native preview on 64 reciprocal matchups. Both six-order policies use the same number of calls to the BC actor and the same simulation budget.", "",
        "| Opponent forecast | Negative log likelihood ↓ | Exact joint reply | Full-game score |",
        "|---|---:|---:|---:|",f"| Alphabetical incumbent | — | — | {scores['incumbent']:.2%} |",
        f"| Six orderings, frozen learned correction | {metrics('fixed','weighted_nll'):.3f} | {metrics('fixed','weighted_top1'):.2%} | {scores[games.ARM]:.2%} |",
        f"| Six orderings, retrained correction | {metrics('refit','weighted_nll'):.3f} | {metrics('refit','weighted_top1'):.2%} | {scores[ARM]:.2%} |","",
        f"Refitting on roster-averaged logits changed full-game score by {100*delta['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}] versus freezing the original correction. The interval resamples reciprocal fixture pairs within each opponent.", ""]
    if v["screen"]:
        md.append(f"The retrained challenger scored {v['screen']['weighted_score']:.2%} on the 640-game frozen league.")
    else:md.append("The retrained challenger fell short of the one-point promotion margin over the better control.")
    if v["confirmation"]:md.append(f"The independent confirmation score was {v['confirmation']['weighted_score']:.2%}.")
    md+=["","[Protocol](protocol.md) · [Training and validation fours, seeds and fixtures](logits.json) · [Matched full-game outcomes and fours](selection.json) · [Frozen league result](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("select","screen","report"));p.add_argument("--jobs",type=int,default=20)
    args=p.parse_args();data.init()
    if args.stage=="select":select(args.jobs)
    elif args.stage=="screen":screen(args.jobs)
    else:report()

