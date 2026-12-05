"""Score joint versus detached value training on matched complete games."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_onpolicy_final_critic as study
import eval_mb_competitive_final_ppo as panel
from report_mb_belief_team_matrix import names

s,data,league,OUT,RUN=study.s,study.data,study.league,study.OUT,study.RUN
ARMS=(study.BASE,*study.ARMS)


def path(r,arm):
    return RUN/"games"/arm/f"{r['index']}-{r['direction']}.json"


def game(job):
    def player(seed,arm,own,foe,audit):
        return study.policy(seed,arm,study.UPDATES,own,foe,audit)
    runner=s.old.exp.games
    with patch.object(runner,"RUN",RUN),patch.object(runner,"policy",player):
        runner.game(job)


def verify_start():
    proofs=[]
    matrix=data.read(OUT/"inputs.json")["matrix"]
    for op in league.OPPONENTS:
        r=next(r for r in matrix if r["op"]==op)
        ref=data.read(path(r,study.BASE))
        audit={}
        p=study.policy(r["seed"],study.ARMS[0],0,r["own"],r["foe"],audit)
        m=data.Match()
        league.league_opponent(m,op,r["own"],r["foe"])
        m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
        torch.manual_seed(r["sim"]+700000000)
        while True:
            done,reward=m.step(p(m,m.view,data.batch_obs(m.obs())))
            if done:break
        h=hashlib.sha256(json.dumps(m.battle.input_log[2:],sort_keys=True,separators=(",",":")).encode()).hexdigest()
        assert h==ref["digest"] and (1+reward)/2==ref["score"] and audit.get("eligible",0)>0
        proofs.append(dict(**r,digest=h,eligible=audit["eligible"]))
    league.write_locked(OUT/"parity.json",proofs)


def games(baseline,jobs):
    arms=ARMS[:1] if baseline else ARMS[1:]
    paths=[Path(__file__),OUT/"native-order-lock.json",Path(study.__file__),study.symmetry.OUT/"verified.json"]
    if not baseline:
        paths += [study.ckpt(seed,arm,study.UPDATES) for seed in data.SEEDS for arm in arms]
    league.write_locked(OUT/("native-baseline-lock.json" if baseline else "learner-lock.json"),
                        {str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in paths})
    matrix=data.read(OUT/"inputs.json")["matrix"]
    todo=[(r,arm) for r in matrix for arm in arms if not path(r,arm).exists()]
    order=np.random.default_rng(238405).permutation(len(todo))
    s.old.exp.pool(game,[todo[i] for i in order],jobs)
    if baseline:verify_start()


def select():
    with patch.object(panel,"OUT",OUT),patch.object(panel,"ARMS",ARMS),patch.object(panel,"path",path):
        panel.select()


def version(arm,seed):
    paths=[OUT/"selection.json",OUT/"learner-lock.json",OUT/"parity.json",study.ckpt(seed,arm,study.UPDATES)]
    dest=OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(dest,{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in paths})
    return dest


def benchmark(job):
    arm,t=job
    if arm=="parent":
        return s.old.base.labels.inc.ev.play(job)
    def factory(mode,seed,own,foe,role,checkpoint=None):
        if role=="candidate":return study.policy(seed,arm,study.UPDATES,own,foe,{})
        return data.context.ORIGINAL(mode,seed,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):league.play(t)


def screen(jobs):
    with patch.object(panel,"OUT",OUT),patch.object(panel,"version",version),patch.object(panel,"benchmark",benchmark):
        panel.screen(jobs)
    arm=data.read(OUT/"selection.json")["selected"]
    if arm:
        e=panel.league_eval
        d=e.compare(e.label(study.BASE),e.label(arm),"screen",list(data.SEEDS))
        league.write_locked(OUT/"against-slot-average.json",d)


def report():
    stages=("native_lock","native_baseline",*(f"native_{k}{u}" for u in range(study.UPDATES) for k in ("collect","fit")),"games","select","screen")
    states={k:int((RUN/f"{k}.status").read_text()) for k in stages}
    assert not any(states.values())
    rates=data.read(OUT/"selection.json")
    ver=data.read(OUT/"verified.json")
    proofs=data.read(OUT/"parity.json")
    episodes=[]; rows=[]
    for arm in study.ARMS:
        for u in range(study.UPDATES):
            fit=[data.read(OUT/"updates"/f"{arm}-{seed}-{u+1}.json") for seed in data.SEEDS]
            games=[e for f in fit for e in f["episodes"]]
            episodes.extend(dict(arm=arm,**e) for e in games)
            assert len(games)==256 and all(x["decisions"]>=0 for x in games)
            rows.append(dict(arm=arm,update=u+1,games=len(games),decisions=sum(e["decisions"] for e in games),
                reward=np.mean([e["score"] for e in games]),kl=np.mean([f["stats"]["kl"] for f in fit]),
                critic_pre=np.mean([f["stats"]["critic_pre"] for f in fit]),critic_post=np.mean([f["stats"]["critic_post"] for f in fit])))
    physical=len({(r["index"],r["arm"] if r["update"] else "initial") for r in episodes})
    assert physical==1280 and len(proofs)==5
    league.write_locked(OUT/"training.json",dict(physical_games=physical,curves=rows,episodes=episodes))
    titles=("Fixed slot-averaged policy","PPO with detached value features","PPO with shared actor and value gradients")
    md=["# Training the final joint choice from full-game trajectories","",
        f"Each learner played 192 fitting games per seed across three on-policy PPO updates. The first 64 games per seed were identical for both learners. Together they used {physical:,} full training games. The greedy starting policy reproduced all five checked full-game transcripts.","",
        "| Player | Weighted score on 128 new games | Change from fixed policy, points [paired 95%] | Changed / eligible turns |",
        "|---|---:|---:|---:|"]
    measured=data.read(OUT/"execution-counts.json")["by_arm"] if (OUT/"execution-counts.json").exists() else {}
    for i,(arm,title) in enumerate(zip(ARMS,titles,strict=True)):
        change=count="Reference"
        if i:
            v=rates["paired"][arm+"/"+study.BASE]
            lo,hi=v["interval"]
            change=f"{100*v['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
            a=[r["audit"][i] for r in rates["fixtures"]]
            changed=sum(x.get("changed",0) for x in a)
            count=f"{changed} overrides"
            if arm in measured:
                assert measured[arm]["changed"]==changed
                count=f"{changed} / {measured[arm]['counted']}"
        md.append(f"| {title} | {rates['scores'][arm]:.2%} | {change} | {count} |")
    d=rates["paired"][study.ARMS[1]+"/"+study.ARMS[0]]
    lo,hi=d["interval"]
    md+=["",f"Sharing the critic gradient changed full-game score by {100*d['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}] versus detaching it. The two policies split {d['improved']+d['worsened']} fixtures, with {d['improved']} favoring joint training.","",
          "| Learner | Update | Full games | Executed policy decisions | Training score | KL after update | Critic MSE before → after |","|---|---:|---:|---:|---:|---:|---:|"]
    for x in rows:
        md.append(f"| {titles[ARMS.index(x['arm'])]} | {x['update']} | {x['games']} | {x['decisions']} | {x['reward']:.2%} | {x['kl']:.4f} | {x['critic_pre']:.3f} → {x['critic_post']:.3f} |")
    if measured:
        md+=["","The eligibility counter in the initial log combined proposal-averaging checks with final PPO decisions. Independent replays reproduced all 256 trained-policy transcripts and counted each final decision once. [Verified execution counts](execution-counts.json)"]
    if ver["screen"]:
        d=data.read(OUT/"against-slot-average.json")
        lo,hi=d["paired_95_ci"]
        md+=["",f"The promoted player scored {ver['screen']['weighted_score']:.2%} on 640 frozen games. Its paired change from the 66.79% benchmark was {100*d['weighted_delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]."]
    else:md+=["","Neither learner cleared the one-point promotion threshold on fresh full games."]
    if ver["confirmation"]:
        md+=["",f"The independent 1,280-game confirmation scored {ver['confirmation']['weighted_score']:.2%}."]
    md+=["","[Protocol](protocol.md) · [All fitting episodes, teams, fours and returns](training.json) · [Selection team matrix](team-matrix.md) · [Matched outcomes](selection.json) · [Initial parity](parity.json) · [League verification](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    table=["# Full-game team matrix","","Each row records both native previews. The first two digits in each four are its leads. Slots index the six Pokémon listed below.","","| Seed | Opponent | Own team | Opposing team | Our four | Their four | Seat | Battle seed |","|---:|---|---|---|---|---|---|---:|"]
    for r in rates["fixtures"]:
        table.append(f"| {r['seed']} | {r['op']} | {Path(r['own']).stem} | {Path(r['foe']).stem} | {r['lineup']} | {r['opp_lineup']} | {r['seat']} | {r['sim']} |")
    table+=["","| Team | 1 | 2 | 3 | 4 | 5 | 6 |","|---|---|---|---|---|---|---|"]
    for t in sorted({r[k] for r in rates["fixtures"] for k in ("own","foe")}):
        table.append("| "+" | ".join([Path(t).stem,*names(t)])+" |")
    (OUT/"team-matrix.md").write_text("\n".join(table)+"\n")
    league.write_locked(OUT/"audit.json",dict(stages=states,physical_training_games=physical,seeds=list(data.SEEDS)))
    print("\n".join(md[:12]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("baseline","games","select","screen","report"))
    p.add_argument("--jobs",type=int,default=32)
    args=p.parse_args()
    data.init()
    if args.stage in ("baseline","games"):games(args.stage=="baseline",args.jobs)
    elif args.stage=="select":select()
    elif args.stage=="screen":screen(args.jobs)
    else:report()

