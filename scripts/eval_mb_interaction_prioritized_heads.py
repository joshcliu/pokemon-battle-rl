"""Score the interaction-sampled jointly trained bot and four controls."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import eval_mb_coupled_executed_moves as old
import mb_interaction_prioritized_heads as study

data,league,s=study.data,study.league,study.s
OUT,RUN,ARMS=study.OUT,study.RUN,study.ARMS
TITLES=("Original proposer and search","Previous jointly trained heads","New turns, separate training","New turns, joint proposer alone","New turns, both jointly trained heads")


def path(r,arm):
    return RUN/"games"/arm/f"{r['index']}-{r['direction']}.json"


def game(job):
    runner=s.old.exp.games
    with patch.object(runner,"RUN",RUN),patch.object(runner,"policy",study.policy):
        runner.game(job)


def games(controls,jobs):
    arms=ARMS[:2] if controls else ARMS[2:]
    rows=data.read(OUT/"inputs.json")["matrix"]
    refs=[OUT/"inputs.json",Path(__file__),Path(study.__file__)]
    for seed in data.SEEDS:
        if controls:
            refs.append(study.previous.OUT/"models"/f"{study.previous.JOINT}-{seed}.json")
        else:
            for mode in (study.previous.JOINT,study.previous.SEPARATE):
                refs.append(OUT/"models"/f"{mode}-{seed}.json")
    league.write_locked(OUT/("control-lock.json" if controls else "game-lock.json"),
                        {str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    todo=[(r,a) for r in rows for a in arms if not path(r,a).exists()]
    rng=np.random.default_rng(6283814)
    s.old.exp.pool(game,[todo[i] for i in rng.permutation(len(todo))],jobs)


def select():
    fixtures=[]
    for r in data.read(OUT/"inputs.json")["matrix"]:
        games=[data.read(path(r,a)) for a in ARMS]
        assert all(g[k]==games[0][k] for g in games for k in (*r,"lineup","opp_lineup"))
        fixtures.append(dict(**r,lineup=games[0]["lineup"],opp_lineup=games[0]["opp_lineup"],scores=[g["score"] for g in games],
                             digests=[g["digest"] for g in games],audits=[g["audit"] for g in games]))
    p=np.zeros(len(ARMS));boot=np.zeros((16000,len(ARMS)));rng=np.random.default_rng(608231)
    by={}
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        group=[r for r in fixtures if r["op"]==op]
        pair_scores=[]
        for i in sorted({r["index"] for r in group}):
            a,b=sorted((r for r in group if r["index"]==i),key=lambda v:v["direction"])
            assert (a["own"],a["foe"],a["seed"])==(b["foe"],b["own"],b["seed"])
            pair_scores.append(np.mean([a["scores"],b["scores"]],axis=0))
        x=np.asarray(pair_scores);p+=w*x.mean(0);by[op]=x.mean(0).tolist()
        boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    paired={}
    for i,a in enumerate(ARMS):
        for j,b in enumerate(ARMS[:i]):
            paired[a+"/"+b]=dict(delta=p[i]-p[j],interval=np.quantile(boot[:,i]-boot[:,j],[.025,.975]).tolist())
    picked=study.JOINT if p[-1]>=p[:-1].max()+.01-1e-12 else None
    league.write_locked(OUT/"selection.json",dict(selected=picked,scores=dict(zip(ARMS,p.tolist(),strict=True)),by_opponent=by,paired=paired,fixtures=fixtures))


def version(arm,seed):
    refs=[OUT/"game-lock.json",OUT/"selection.json",OUT/"models"/f"{study.previous.JOINT}-{seed}.json"]
    dest=OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(dest,{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    return dest


def benchmark(job):
    with patch.object(old.previous.onpolicy,"policy",study.policy):
        old.previous.onpolicy.benchmark(job)


def screen(jobs):
    with patch.object(old.previous,"OUT",OUT),patch.object(old.previous,"benchmark",benchmark),patch.object(old.previous,"version",version):
        old.previous.screen(jobs)


def report():
    d=data.read(OUT/"decision.json")
    md=["# Does sampling for both stages improve jointly trained policies?", "",
        f"On 64 matched pilot games, the sampler found a turn with an interaction in {d['eligible']}. Nonzero three-draw conditional outcome differences appeared in {d['new_signal']} sampled games versus {d['old_signal']} originally. The preregistered decision was {'to train' if d['proceed'] else 'to stop at the pilot'}. [Sampling pilot](../"+study.pilot.NAME+"/README.md)"]
    if d["proceed"]:
        assert all((RUN/f"{k}.status").read_text().strip()=="0" for k in ("lock","gate","replay","ends","fit","controls","games","select","screen"))
        row=data.read(OUT/"selection.json")
        selected=data.read(OUT/"boards.json")
        md.extend(["",f"Each player trained on one board from each of the same {len(selected)} games. The interaction sampler replaced {sum(r['sampled'] for r in selected)} boards or retained the same turn if it served both criteria. The collection used {sum(r['extra'] for r in selected)} extra native terminal continuations and preserved the matched three-draw estimate for each distinct action. The new players used the exact original optimizer and priors.", "",
                   "| Player | Weighted score | Changed shortlist / offers | Final overrides / available |","|---|---:|---:|---:|"])
        for i,(arm,title) in enumerate(zip(ARMS,TITLES,strict=True)):
            count=lambda k:sum(r["audits"][i].get(k,0) for r in row["fixtures"])
            md.append(f"| {title} | {row['scores'][arm]:.2%} | {count('proposal_changes')} / {count('offers')} | {count('overrides')} / {count('changes_available')} |")
        md+=["","| Paired full-game effect | Change, points [95%] |","|---|---:|"]
        for label,arm in (("New vs original training sampler",study.OLD),("Joint vs separate objective on new turns",study.SEPARATE),
                          ("Adding final authority to the new joint proposer",study.PROPOSE),("New joint player vs original proposer and search",study.BASE)):
            v=row["paired"][study.JOINT+"/"+arm];lo,hi=v["interval"]
            md.append(f"| {label} | {100*v['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] |")
        md.append(f"\nThe locked selection decision was {row['selected'] or 'no challenger advanced'}.")
        for key in ("screen","confirmation"):
            z=data.read(OUT/"verified.json")[key]
            if z:
                md.append(f"The {key} score was {z['weighted_score']:.2%} across {z['games']} games.")
        matrix=study.previous.old.prior.heads.matrix_report
        with patch.object(matrix.exp,"OUT",OUT):
            matrix.main()
        md+=["","[Exact validation teams and native fours](team-matrix.md) · [Fitting games and sampling choice](boards.json) · [Paired results](selection.json)"]
    md+=["","[Locked protocol](protocol.md)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("controls","games","select","screen","report"))
    p.add_argument("--jobs",type=int,default=36)
    args=p.parse_args()
    data.init()
    go=data.read(OUT/"decision.json")["proceed"]
    if args.stage=="report":
        report()
    elif not go:
        if args.stage=="select":
            league.write_locked(OUT/"selection.json",dict(selected=None,scores={},fixtures=[]))
        if args.stage=="screen":
            league.write_locked(OUT/"verified.json",dict(screen=None,confirmation=None))
        print("Predeclared pilot stop.",flush=True)
    elif args.stage in ("controls","games"):
        games(args.stage=="controls",args.jobs)
    elif args.stage=="select":
        select()
    else:
        screen(args.jobs)

