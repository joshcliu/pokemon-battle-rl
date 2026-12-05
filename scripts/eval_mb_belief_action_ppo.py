"""Matched full games, supervised diagnostics and the locked 70% confirmation."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_belief_actor_play as play
import train_mb_belief_action_ppo as train

exp,net,data,league,inc=play.exp,play.net,play.data,play.league,play.inc
base=exp.games
ARMS=("incumbent",*exp.ARMS,*exp.GUIDED)
TITLES=("Incumbent","Terminal PPO","PPO with opponent prediction","PPO with prediction and paired returns",
        "Belief PPO guiding simulated replies","Paired belief PPO guiding simulated replies")


def chooser(seed,arm,own,foe,audit):
    return play.policy(seed,arm,exp.UPDATES,own,foe)


def path(r,a):return exp.RUN/"games"/a/f"{r['index']}-{r['direction']}.json"


def game(t):
    with patch.object(base,"RUN",exp.RUN),patch.object(base,"policy",chooser):
        base.game(t)


def contrast(boot,avg,i,j):
    return dict(delta=float(avg[i]-avg[j]),interval=np.quantile(boot[:,i]-boot[:,j],[.025,.975]).tolist())


def select(jobs):
    refs=[Path(__file__),Path(play.__file__),Path(net.__file__),Path(train.__file__),exp.OUT/"ppo-inputs.json",
          exp.OUT/"inputs.json",data.ROOT/"simulator/belief_ppo_reply.cjs",
          *[net.ckpt(s,a,exp.UPDATES) for s in data.SEEDS for a in exp.ARMS]]
    league.write_locked(exp.OUT/"checkpoint-lock.json",{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    matrix=exp.inputs()["matrix"]
    tasks=[(r,a) for r in matrix for a in ARMS if not path(r,a).exists()]
    rng=np.random.default_rng(79205624)
    exp.pool(game,[tasks[i] for i in rng.permutation(len(tasks))],jobs)
    rows=[]
    for r in matrix:
        results=[data.read(path(r,a)) for a in ARMS];g=results[0]
        assert all(all(x[k]==g[k] for k in (*r,"lineup","opp_lineup")) for x in results)
        rows.append(dict(**r,lineup=g["lineup"],opp_lineup=g["opp_lineup"],scores=[x["score"] for x in results],
                         digests=[x["digest"] for x in results]))
    avg=np.zeros(len(ARMS));boot=np.zeros((24000,len(ARMS)));by_op={};by_seed={s:np.zeros(len(ARMS)) for s in data.SEEDS}
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        ix=sorted({r["index"] for r in rows if r["op"]==op})
        x=np.stack([np.mean([r["scores"] for r in rows if r["index"]==i],0) for i in ix])
        by_op[op]=x.mean(0).tolist();avg+=w*x.mean(0)
        boot+=w*x[rng.integers(len(ix),size=(len(boot),len(ix)))].mean(1)
        for s in data.SEEDS:by_seed[s]+=w*np.mean([r["scores"] for r in rows if r["op"]==op and r["seed"]==s],0)
    assert np.allclose(np.mean(list(by_seed.values()),axis=0),avg)
    diffs={arm:contrast(boot,avg,i,0) for i,arm in enumerate(ARMS) if i}
    for i,j in ((2,1),(3,2),(4,2),(5,3)):
        diffs[ARMS[i]+"_minus_"+ARMS[j]]=contrast(boot,avg,i,j)
    best=1+int(avg[1:].argmax());selected=ARMS[best] if avg[best]-avg[0]>=.01 else None
    outcome=dict(selected=selected,scores=dict(zip(ARMS,avg.tolist(),strict=True)),paired=diffs,by_opponent=by_op,
                 by_seed={s:z.tolist() for s,z in by_seed.items()},fixtures=rows)
    league.write_locked(exp.OUT/"selection.json",outcome)
    print(outcome["scores"],selected,flush=True)


def version(a,s):
    refs=[exp.OUT/"checkpoint-lock.json",exp.OUT/"selection.json",net.ckpt(s,exp.GUIDED.get(a,a),exp.UPDATES)]
    dest=exp.OUT/"versions"/f"{a}-{s}.json"
    league.write_locked(dest,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    return dest


def game_league(t):
    arm,task=t
    if arm=="parent":return inc.ev.play(t)
    def factory(mode,s,own,foe,role,checkpoint=None):
        if role!="candidate":return data.context.ORIGINAL(mode,s,own,foe,role,checkpoint)
        return chooser(s,arm,own,foe,{})
    with patch.object(league,"battle_policy",factory):league.play(task)


def forecast_metrics(rows):
    result={}
    for o,w in data.read(league.OUT/"weights.json")["weights"].items():
        r=[x for x in rows if x["op"]==o];exact=[x for x in r if x["both"]]
        result[o]=dict(positions=len(r),joint=len(exact),loss=float(np.mean([x["neural_loss"] for x in r])),
            frequency_loss=float(np.mean([x["frequency_loss"] for x in r])),
            accuracy=float(np.mean([x["pick"]==exp.CLASSES*x["y"][0]+x["y"][1] for x in exact])),
            frequency_accuracy=float(np.mean([x["frequency_pick"]==exp.CLASSES*x["y"][0]+x["y"][1] for x in exact])))
    weights=data.read(league.OUT/"weights.json")["weights"]
    return dict(by_opponent=result,**{k:sum(weights[o]*result[o][k] for o in result) for k in ("loss","frequency_loss","accuracy","frequency_accuracy")})


def forecast_job(s):
    rows=data.load_gzip(net.cache_file(s));held=[r for r in rows if r["validation"]]
    frequencies=np.ones((exp.CLASSES,exp.CLASSES),np.float32)
    for r in rows:
        a,b=r["y"]
        if not r["validation"] and min(a,b)>=0:frequencies[a,b]+=1
    base_report=data.read(exp.OUT/"forecast"/f"seed-{s}.json")
    result={"pretrained":forecast_metrics(base_report["held"])}
    for a in exp.ARMS[1:]:
        result[a]=forecast_metrics(net.metrics(net.frozen(s,a,exp.UPDATES),held,frequencies))
    league.write_locked(exp.OUT/"forecast"/f"final-{s}.json",result)


def report():
    statuses={k:int((exp.RUN/f"{k}.status").read_text()) for k in ("data","roots","forecast","identity","ppo","forecast_final","select","screen")}
    assert not any(statuses.values())
    s,c=[data.read(exp.OUT/(k+".json")) for k in ("selection","verified")]
    inputs=exp.inputs();metrics={};budgets={}
    for a in exp.ARMS:
        for seed in data.SEEDS:
            rows=[data.read(exp.OUT/"updates"/a/f"{seed}-{u+1}.json") for u in range(exp.UPDATES)]
            counts={k:sum(r[k] for r in rows) for k in ("episodes","decisions","searches","paired_boards","paired_outcomes")}
            assert counts["episodes"]==256 and counts["paired_outcomes"]==(1216 if a==exp.ARMS[2] else 0)
            budgets[f"{a}-{seed}"]=counts
    for a in ("pretrained",*exp.ARMS[1:]):
        rec=[data.read(exp.OUT/"forecast"/f"final-{seed}.json")[a] for seed in data.SEEDS]
        metrics[a]={k:float(np.mean([r[k] for r in rec])) for k in ("accuracy","frequency_accuracy","loss","frequency_loss")}
    league.write_locked(exp.OUT/"audit.json",dict(stages=statuses,training=budgets,forecast=metrics))
    n=data.read(exp.OUT/"public-examples.json")
    lines=["# Does predicting the other side help PPO choose the allied move pair?", "",
      f"The public forecaster saw {sum(r['rows'] for r in n if not r['validation']):,} positions on 256 fitting matchups. It was assessed on {sum(r['rows'] for r in n if r['validation']):,} positions on 64 roster-disjoint fixtures. The labels identify a switch or one of four named moves and its observed target for each active opposing Pokémon. They aggregate Mega variants and switch destinations. Turns with only one revealed action contribute a marginal likelihood. Predictions receive the public board and three turns of visible history.",
      "",f"All three PPO arms started with the same pretrained attention block and a zero final score correction. Each arm played 256 full opening games per seed on a schedule drawn from {len(inputs['training_teams'])} fitting rosters with native BC preview. The plain arm trained on terminal return with its reply features masked. The belief arms continued to fit visible replies and used their forecasts in scoring allied commands. The paired arm added 1,216 archived natural terminal outcomes per seed. Each rollout optimized the choice among the incumbent's eight simulated candidates.","",
      "| Challenger | Weighted score, 128 full games | Change vs incumbent, points [paired 95%] |","|---|---:|---:|"]
    for a,title in zip(ARMS,TITLES,strict=True):
        d=s["paired"].get(a);desc="Reference" if not d else f"{100*d['delta']:+.2f} [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}]"
        lines.append(f"| {title} | {s['scores'][a]:.2%} | {desc} |")
    lines+=["","| Forecast checkpoint | Joint move-and-target accuracy | Negative log likelihood |","|---|---:|---:|",
      f"| Public-mask frequency control | {metrics['pretrained']['frequency_accuracy']:.2%} | {metrics['pretrained']['frequency_loss']:.3f} |"]
    for a,t in zip(("pretrained",*exp.ARMS[1:]),("Before PPO","Belief PPO","Paired belief PPO"),strict=True):
        lines.append(f"| {t} | {metrics[a]['accuracy']:.2%} | {metrics[a]['loss']:.3f} |")
    if c["screen"]:
        lines+=["",f"The promoted policy scored {c['screen']['weighted_score']:.2%} on the frozen 640-game league."]
    else:lines+=["","All challengers fell short of the one-point gain needed for league promotion."]
    if c["confirmation"]:lines+=["",f"The separate 1,280-game confirmation scored {c['confirmation']['weighted_score']:.2%}."]
    lines+=["","The interval resamples whole reciprocal pairs within frozen opponent and conditions on the four seed checkpoints. The search-guided variants use the same candidate and simulation budgets. They average incumbent and neural reply log probabilities at the first opposing action in modeled worlds.",
           "","[Protocol](protocol.md) · [Exact training and evaluation team matrices](inputs.json) · [Training fours and updates](updates/) · [Full-game fours, outcomes, seeds and paired comparisons](selection.json) · [Forecast tests](forecast/) · [Run and budget checks](audit.json) · [Frozen league result](verified.json)"]
    (exp.OUT/"README.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("forecast_final","select","screen","report","drive"));p.add_argument("--jobs",type=int,default=40);args=p.parse_args()
    data.init()
    if args.stage=="forecast_final":exp.pool(forecast_job,list(data.SEEDS),4)
    elif args.stage=="select":select(args.jobs)
    elif args.stage=="screen":
        selected=data.read(exp.OUT/"selection.json")["selected"]
        with patch.object(base.gate,"OUT",exp.OUT),patch.object(base.gate,"ARM",selected),patch.object(base.gate,"version",version),patch.object(base.gate,"play",game_league):
            base.gate.screen(args.jobs)
    elif args.stage=="report":report()
    else:
        import drive_mb_natural_actor_recovery as runner
        for k in ("forecast_final","select","screen","report"):
            runner.stage(exp.RUN,k,"eval_mb_belief_action_ppo.py",k,"--jobs",args.jobs)

