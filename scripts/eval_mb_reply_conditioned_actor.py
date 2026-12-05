"""A matched two-by-two test of forecast and terminal-trained allied responses."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import eval_mb_decision_weighted_replies as controls
import train_mb_reply_conditioned_actor as train

study,data,league = train.study,train.data,train.league
ARMS=(study.FROZEN,study.FOCUS,study.ACTOR,study.BOTH)
NAMES=("Frozen policy","Updated opponent forecast alone","Updated allied chooser alone","Both updates")
RUN,OUT=study.RUN,study.OUT


def path(r,a):
    if a in ARMS[:2]:return controls.path(r,a)
    return RUN/"games"/a/f"{r['index']}-{r['direction']}.json"


def game(task):
    with patch.object(study.exp.games,"RUN",RUN),patch.object(study.exp.games,"policy",train.policy):
        study.exp.games.game(task)


def play(jobs):
    refs=[Path(__file__),OUT/"fit-inputs.json",OUT/"branches.json",study.labels.OUT/"inputs.json",study.labels.OUT/"learners-lock.json"]
    refs += [train.checkpoint(s) for s in data.SEEDS]
    league.write_locked(OUT/"game-lock.json",{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    matrix=data.read(study.labels.OUT/"inputs.json")["matrix"]
    work=[(r,a) for r in matrix for a in ARMS[2:] if not path(r,a).exists()]
    rng=np.random.default_rng(215830)
    study.exp.pool(game,[work[i] for i in rng.permutation(len(work))],jobs)


def select():
    rows=[]
    for r in data.read(study.labels.OUT/"inputs.json")["matrix"]:
        games=[data.read(path(r,a)) for a in ARMS]
        assert all(g[k]==games[0][k] for g in games for k in (*r,"lineup","opp_lineup"))
        for k in (2,3):
            if not train.model(r["seed"])["strength"]:assert games[k]["digest"]==games[k-2]["digest"]
        rows.append(dict(**r,lineup=games[0]["lineup"],opp_lineup=games[0]["opp_lineup"],scores=[g["score"] for g in games],
                         changed=[g["audit"].get("changes",0) for g in games[2:]],digests=[g["digest"] for g in games]))
    rng=np.random.default_rng(4283001);boot=np.zeros((24000,4));mean=np.zeros(4);by={}
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        group=[r for r in rows if r["op"]==op]
        pair=[]
        for i in sorted({r["index"] for r in group}):
            a,b=sorted((r for r in group if r["index"]==i),key=lambda r:r["direction"])
            assert a["own"]==b["foe"] and a["foe"]==b["own"] and a["seed"]==b["seed"]
            pair.append(np.mean([a["scores"],b["scores"]],0))
        x=np.asarray(pair);by[op]=x.mean(0).tolist();mean+=w*x.mean(0)
        boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    effects={}
    for name,i,j in (("both_vs_actor",3,2),("both_vs_forecast",3,1),("both_vs_frozen",3,0),("actor_vs_frozen",2,0),("forecast_vs_frozen",1,0)):
        d=controls.study.games.wide_eval.stats.contrast(boot,mean,i,j)
        d.update(improved=sum(r["scores"][i]>r["scores"][j] for r in rows),worsened=sum(r["scores"][i]<r["scores"][j] for r in rows))
        effects[name]=d
    c=np.array([1,-1,-1,1]);effects["interaction"]=dict(delta=float(mean@c),interval=np.quantile(boot@c,[.025,.975]).tolist())
    promote=ARMS[-1] if mean[3]>=max(mean[:3])+.01-1.e-12 else None
    league.write_locked(OUT/"selection.json",dict(selected=promote,order=ARMS,scores=dict(zip(ARMS,mean.tolist(),strict=True)),
                    paired=effects,by_opponent=by,fixtures=rows))
    print(mean,promote,flush=True)


def version(a,s):
    refs=[OUT/"game-lock.json",OUT/"selection.json",train.checkpoint(s),train.reply.path(study.FOCUS,s)]
    file=OUT/"versions"/f"{a}-{s}.json"
    league.write_locked(file,{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    return file


def league_game(task):
    a,t=task
    if a=="parent":return study.labels.inc.ev.play(task)
    def factory(mode,s,own,foe,role,checkpoint=None):
        if role=="candidate":return train.policy(s,a,own,foe,{})
        return data.context.ORIGINAL(mode,s,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):league.play(t)


def screen(jobs):
    gate=study.exp.games.gate
    with patch.object(gate,"OUT",OUT),patch.object(gate,"ARM",study.BOTH),patch.object(gate,"version",version),patch.object(gate,"play",league_game):
        gate.screen(jobs)


def report():
    selection=data.read(OUT/"selection.json");branches=data.read(OUT/"branches.json");v=data.read(OUT/"verified.json")
    outcomes=data.read(OUT/"returns.json");rows=selection["fixtures"]
    keys=("lock","smoke","roots","end","fit","games","select","screen")
    statuses={k:int((RUN/f"{k}.status").read_text()) for k in keys}
    assert all(x==0 for x in statuses.values())
    def interval(x,key):
        lo,hi=x["interval"]
        return f"{100*x[key]:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
    md=["# Does learning both parts help on full battles?","",
        f"We played {outcomes['terminal_games']:,} counterfactual continuations from {branches['fitting']['boards']} fitting and {branches['validation']['boards']} held-out positions. Each position came from a separate matchup where knowing the opposing order had changed the planner’s preferred move. Fitting used the terminal score under a fresh opposing reply, with the original six-order policy playing subsequent turns.","",
        "| Opponent forecast and allied chooser | Weighted full-game score | Change vs frozen, points [paired 95%] |",
        "|---|---:|---:|"]
    for i,(a,title) in enumerate(zip(ARMS,NAMES,strict=True)):
        k=(None,"forecast_vs_frozen","actor_vs_frozen","both_vs_frozen")[i]
        md.append(f"| {title} | {selection['scores'][a]:.2%} | {interval(selection['paired'][k],'delta') if k else 'Reference'} |")
    md+=["",f"The allied update changed {sum(r['changed'][0] for r in rows)} choices with the frozen forecast and {sum(r['changed'][1] for r in rows)} with the updated forecast. Each arm played the same 256 full games. The combined player’s change against updating only the forecast was {interval(selection['paired']['both_vs_forecast'],'delta')} points. Against updating only the allied chooser, it was {interval(selection['paired']['both_vs_actor'],'delta')} points.",
        "",f"The factorial interaction was {interval(selection['paired']['interaction'],'delta')} points. This measures whether combining the two updates adds more than the sum of their separate effects.","",
        "| Informed allied move minus original move | Fitting boards, points [95%] | Held-out boards, points [95%] |","|---|---:|---:|"]
    for k,title in (("forecast","Estimated by the informed search"),("observed","Terminal score with original opposing move committed"),("natural","Terminal score with a fresh natural opposing move"),("interaction","Extra benefit of committing the original opposing move"),("trained_choice","Terminal score of the public chooser versus original, measured pair only")):
        md.append(f"| {title} | {interval(branches['fitting']['metrics'][k],'mean')} | {interval(branches['validation']['metrics'][k],'mean')} |")
    h=branches["validation"]["metrics"]["fresh_reply_agreement"]["mean"]
    md+=["",f"On held-out boards, a fresh opponent draw repeated the originally recorded order {h:.1%} of the time. The branch estimates apply to the subset of turns where the two planners originally disagreed. The full-game factorial starts at native preview. Its intervals resample reciprocal roster pairs within opponent.","",
         f"Training-only cross-validation chose allied update strengths {', '.join(str(train.model(s)['strength']) for s in data.SEEDS)} for seeds 2 through 5."]
    md+=["",f"The combined player scored {v['screen']['weighted_score']:.2%} on the frozen 640-game league." if v["screen"] else "The combined player did not clear the one-point promotion margin over all three controls."]
    if v["confirmation"]:md+=["",f"Independent 1,280-game confirmation scored {v['confirmation']['weighted_score']:.2%}."]
    md+=["","## How the updates transferred across opponents","",
         "| Opponent | Frozen | Updated forecast | Updated chooser | Both |","|---|---:|---:|---:|---:|"]
    for op in league.OPPONENTS:
        md.append("| "+op+" | "+" | ".join(f"{v:.2%}" for v in selection["by_opponent"][op])+" |")
    md+=["","## Held-out battle examples",""]
    ends={r["index"]:r["draws"] for r in outcomes["rows"]}
    candidates=sorted((r for r in data.read(OUT/"boards.json")["rows"] if r["validation"]),key=lambda r:r["index"])
    wanted={"only_observed","either"}
    for r in candidates:
        draws=ends[r["index"]]
        if all(e["natural"]==r["order"] for e in draws):continue
        means={tag:np.mean([e["scores"][tag] for e in draws],axis=0) for tag in ("observed","natural")}
        observed,natural=means["observed"],means["natural"]
        if observed[1]<=observed[0]:continue
        kind="either" if natural[1]>natural[0] else "only_observed"
        if kind not in wanted:continue
        wanted.remove(kind)
        md.append(f"- {Path(r['own']).stem} against {Path(r['foe']).stem}, {r['op']}, seed {r['seed']}, turn {r['turn']}. Knowing the order `{r['order']}` changed our move from `{draws[0]['orders'][0]}` to `{draws[0]['orders'][1]}`. With that order committed, their mean terminal scores were {observed[0]:.0%} and {observed[1]:.0%}. With freshly drawn opposing moves, they were {natural[0]:.0%} and {natural[1]:.0%}.")
    md+=["","Examples use the first qualifying held-out fixture in index order for each observed pattern. Each score averages two matched draws."]
    md+=["","[Protocol](protocol.md) · [Exact rosters, leads, reserves and seeds](../sketch5-mb-decision-weighted-replies/team-matrix.md) · [All full-game outcomes](selection.json) · [Training boards and lineups](boards.json) · [Paired terminal branches](returns.json) · [Frozen league verification](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    league.write_locked(OUT/"audit.json",dict(stages=statuses,terminal_games=outcomes["terminal_games"],four_arm_games=len(rows)*4,seeds=list(data.SEEDS)))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("games","select","screen","report"));p.add_argument("--jobs",type=int,default=32)
    args=p.parse_args();data.init()
    if args.stage=="games":play(args.jobs)
    elif args.stage=="select":select()
    elif args.stage=="screen":screen(args.jobs)
    else:report()

