"""Check search-aware proposal learning on restored boards and promote only a qualified policy."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import train_mb_search_aware_proposals as train

study, original, data, league = train.study, train.original, train.data, train.league
OUT, RUN = study.OUT, study.RUN
base = study.study
ARMS = (base.PARENT, base.FREE, train.SIMPLE, train.EXECUTED)
PROPOSE = base.proposals


def policy(seed, arm, own, foe, audit):
    if arm in ARMS[:2]:
        return original.policy(seed, arm, own, foe, audit)
    engine = original.policy(seed, base.FREE, own, foe, audit)
    @torch.no_grad()
    def choose(match, view, raw):
        def propose(seed, raw, view, ids, pairs):
            extra = PROPOSE(seed, raw, view, ids, pairs)
            if len(extra) != 4:
                return extra
            frame = original.fit.actor.frame(seed, {k:v[0].numpy() for k,v in raw.items()}, view, only=pairs[extra].tolist())
            subset = int(train.logits(train.trained(arm, seed), [frame]).argmax(1))
            audit["changed_subset"] = audit.get("changed_subset",0)+int(subset!=0)
            return [extra[j] for j in study.SUBSETS[subset]]
        with patch.object(base, "proposals", propose):
            return engine(match, view, raw)
    return choose


def path(row,arm):
    return RUN/"games"/arm/f"{row['index']}-{row['direction']}.json"


def game(job):
    with patch.object(base.exp.games, "RUN", RUN), patch.object(base.exp.games, "policy", policy):
        base.exp.games.game(job)


def select(jobs):
    if not data.read(OUT/"branches.json")["passed"]:
        league.write_locked(OUT/"selection.json", dict(played=False, selected=None))
        return
    files = [Path(__file__), OUT/"fit-lock.json", OUT/"branches.json", OUT/"inputs.json"]
    files.extend(train.checkpoint(arm,seed) for arm in ARMS[2:] for seed in data.SEEDS)
    league.write_locked(OUT/"game-lock.json", {str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files})
    matrix=data.read(OUT/"inputs.json")["matrix"]
    todo=[(r,a) for r in matrix for a in ARMS if not path(r,a).exists()]
    order=np.random.default_rng(25700193).permutation(len(todo))
    base.exp.pool(game, [todo[k] for k in order], jobs)
    rows=[]
    for r in matrix:
        g=[data.read(path(r,a)) for a in ARMS]
        assert all(x[k]==g[0][k] for x in g for k in (*r,"lineup","opp_lineup"))
        rows.append(dict(**r,lineup=g[0]["lineup"],opp_lineup=g[0]["opp_lineup"],scores=[x["score"] for x in g]))
    point=np.zeros(4)
    boot=np.zeros((24000,4))
    rng=np.random.default_rng(260031)
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        grp=[r for r in rows if r["op"]==op]
        values=[]
        for i in sorted({r["index"] for r in grp}):
            a,b=sorted((r for r in grp if r["index"]==i), key=lambda r:r["direction"])
            assert (a["own"],a["foe"],a["seed"])==(b["foe"],b["own"],b["seed"])
            values.append(np.mean([a["scores"],b["scores"]],axis=0))
        x=np.array(values)
        point+=w*x.mean(0)
        boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    paired={a:dict(delta=float(point[3]-point[j]), interval=np.quantile(boot[:,3]-boot[:,j],[.025,.975]).tolist()) for j,a in enumerate(ARMS[:3])}
    passed=point[3]>=max(point[:3])+.01-1e-12
    league.write_locked(OUT/"selection.json",dict(played=True,selected=ARMS[3] if passed else None,paired=paired,scores=dict(zip(ARMS,point.tolist(),strict=True)),fixtures=rows))


def version(arm,seed):
    files=[OUT/"game-lock.json",OUT/"selection.json",train.checkpoint(arm,seed)]
    dest=OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(dest,{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files})
    return dest


def benchmark(job):
    arm,task=job
    if arm=="parent":
        return base.base.labels.inc.ev.play(job)
    def factory(mode,seed,own,foe,role,checkpoint=None):
        if role=="candidate":
            return policy(seed,arm,own,foe,{})
        return data.context.ORIGINAL(mode,seed,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):
        league.play(task)


def screen(jobs):
    gate=base.exp.games.gate
    with patch.object(gate,"OUT",OUT),patch.object(gate,"ARM",train.EXECUTED),patch.object(gate,"version",version),patch.object(gate,"play",benchmark):
        gate.screen(jobs)


def report():
    stages={k:int((RUN/f"{k}.status").read_text()) for k in ("trace","end","fit","select","screen")}
    assert all(v==0 for v in stages.values())
    evidence=data.read(OUT/"branches.json")
    selected=data.read(OUT/"selection.json")
    verified=data.read(OUT/"verified.json")
    counts=data.read(OUT/"returns.json")
    docs=["# Training the proposer on the move that search plays","",
        f"Six possible two-move shortlists were reconstructed with the deployment search on each of 160 boards. The first proposal pair reproduced the deployed move on every board. Each action with an existing matched outcome reused it. The missing protected actions and exact repeated-action checks required {counts['added_games']} additional terminal games.","",
        "| Board split | At least two different moves could be played | Gain with draw-based subset selection | Mean-return PPO vs initial | Executed-return PPO vs initial | Executed-return minus mean-return PPO |",
        "|---|---:|---:|---:|---:|---:|"]
    def fmt(x):
        lo,hi=x["interval"]
        return f"{100*x['mean']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
    for group,title in (("unused_fitting","128 fitting boards"),("held","32 held-out boards")):
        stats=evidence["stats"][group]
        metrics=stats["metrics"]
        docs.append("| "+" | ".join([title,f"{stats['variable']} / {stats['boards']}",fmt(metrics["split_gain"]),*(fmt(metrics[k]) for k in ("mean_gain","executed_gain","executed_vs_mean"))])+" |")
    docs+=["","Changes are percentage points with matched 95% intervals over board matchups. The draw-based selector uses three draws for selection and the other three for scoring. Both learned policies use four fitting draws. Their fitting diagnostics use the two untouched draws and their validation diagnostics use all six draws from separate rosters.","",
           "The learner chooses two legal joint orders for the planner. Its counterfactual training return is the outcome of the order search would actually execute. A protected command can win for all six proposal pairs, in which case the proposer cannot change the outcome at this board."]
    if selected["played"]:
        docs+=["","| Player | Full-game weighted score |","|---|---:|"]
        for a in ARMS:docs.append(f"| {a} | {selected['scores'][a]:.2%} |")
        docs+=["","[Exact full-game teams, submitted fours and outcomes](selection.json)"]
    else:
        docs+=["","The learned policy missed the prespecified branch threshold for playing a new 128-game panel. The verified league high remains the independently measured score of the original proposer on the development league."]
    if verified["screen"]:
        docs+=["",f"The search-aware policy scored {verified['screen']['weighted_score']:.2%} over 640 league games."]
    if verified["confirmation"]:
        docs+=["",f"It scored {verified['confirmation']['weighted_score']:.2%} on the 1,280-game confirmation."]
    docs+=["","[Locked protocol](protocol.md) · [Exact training teams and commands](../sketch5-mb-ppo-alternative-moves/boards.json) · [All search winners](traces.json) · [All matched outcomes](returns.json) · [Branch decision](branches.json) · [Credit assignment by opponent](credit.md) · [Exact fixture schedule](inputs.json) · [Original selection and league results](../sketch5-mb-ppo-alternative-moves/league-comparison.md)"]
    (OUT/"README.md").write_text("\n".join(docs)+"\n")
    league.write_locked(OUT/"audit.json",dict(stages=stages,added_terminal=counts["added_games"],trained_checkpoints=8,league=verified))
    print("\n".join(docs[:9]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("select","screen","report"))
    parser.add_argument("--jobs",type=int,default=32)
    args=parser.parse_args()
    data.init()
    if args.stage=="select":select(args.jobs)
    elif args.stage=="screen":screen(args.jobs)
    else:report()

