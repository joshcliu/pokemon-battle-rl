"""Full-game evaluation, initialization parity and component checks for proposal-actor PPO."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_natural_actor_ppo as study
import mb_partner_proposals as league_eval

data,league,inc=study.data,study.league,study.study.cross.incumbent
CONTROL="incumbent"
MODES=("searched","actor")


def policy(s,arm,u,own,foe,mode):
    # The archived policy reads the contextual encoder and head once on construction.
    # The frozen players use their own policies after this patch leaves scope.
    if arm==CONTROL:
        return inc.policy(s,own,foe,"modalreply") if mode=="searched" else study.ctx.policy(s,own,foe,"actor")
    m=study.frozen(s,arm,u)
    with patch.object(study.ctx,"trained",lambda _: (m.head,m.encoder)):
        return inc.policy(s,own,foe,"modalreply") if mode=="searched" else study.ctx.policy(s,own,foe,"actor")


def matches():
    return [r for r in data.fixture_bank() if r["validation"]]


@torch.no_grad()
def episode(r,j,arm,mode,u):
    original=data.read(inc.trial_path("modalreply",r,j))
    assert all(original[k]==v for k,v in r.items())
    own,foe,s,sim=r["own"],r["foe"],r["seed"],original["sim"]
    act=policy(s,arm,u,own,foe,mode)
    m=data.Match();league.league_opponent(m,r["op"],own,foe)
    m.reset(own,foe,sim,r["seat"],preview="native")
    assert (m.lineup,m.opponent.lineup)==(original["lineup"],original["opp_lineup"])
    torch.manual_seed(sim+700000000)
    while True:
        done,reward=m.step(act(m,m.view,data.batch_obs(m.obs())))
        if done:break
    digest=hashlib.sha256(json.dumps(m.battle.input_log[2:],sort_keys=True,separators=(",",":")).encode()).hexdigest()
    if mode=="searched" and (arm==CONTROL or u==0):
        assert reward==original["reward"],(r,sim,original["reward"],reward)
    return dict(**r,rep=j,arm=arm,mode=mode,update=u,sim=sim,lineup=m.lineup,opp_lineup=m.opponent.lineup,
                reward=reward,digest=digest,requests=len(m.battle.input_log[2:]),turns=m.battle.turn)


def parity_one(r):
    dest=study.RUN/"parity"/f"{r['index']}.json"
    if dest.exists():return
    result={}
    for mode in MODES:
        orig=episode(r,0,CONTROL,mode,0)
        actual=episode(r,0,study.ARMS[1],mode,0)
        assert (actual["digest"],actual["reward"])==(orig["digest"],orig["reward"])
        result[mode]=actual
    league.write_locked(dest,result)


def parity(jobs):
    rs=[next(r for r in matches() if r["op"]==op and r["seed"]==data.SEEDS[i%4]) for i,op in enumerate(league.OPPONENTS)]
    study.pool(parity_one,rs,jobs)
    rows=[data.read(study.RUN/"parity"/f"{r['index']}.json") for r in rs]
    league.write_locked(study.OUT/"parity.json",dict(fixtures=rows,requests=sum(row[m]["requests"] for row in rows for m in MODES)))
    print("matched all",len(rows)*2,"initial game transcripts",flush=True)


def evalfile(mode,arm,i,j):
    return study.RUN/"validation"/mode/arm/f"{i}-{j}.json"


def play_one(task):
    r,j,arm,mode=task
    dest=evalfile(mode,arm,r["index"],j)
    if not dest.exists():league.write_locked(dest,episode(r,j,arm,mode,study.UPDATES if arm!=CONTROL else 0))


def branch_check():
    bank=data.read(study.breadth.base.source.OUT/"natural.json")["outcomes"]
    rows=[]
    for fixture in data.read(study.study.OUT/"matrix.json"):
        if not fixture["validation"] or not fixture["boards"]:continue
        i=fixture["index"];s=fixture["seed"]
        for k,frames in data.load_gzip(study.rootfile(i)).items():
            y=np.mean(bank[f"{i}-{k}"],axis=0)
            choices=[]
            for a in (CONTROL,*study.ARMS):
                model=study.frozen(s,study.ARMS[0] if a==CONTROL else a,0 if a==CONTROL else study.UPDATES)
                with torch.no_grad():z,_=model([frames[s]])
                choices.append(int(z[0].argmax()))
            rows.append(dict(index=i,key=k,op=fixture["op"],seed=s,choices=choices,v=(y[choices]-y[choices[0]]).tolist()))
    metrics=study.breadth.payoff.paired(rows)
    return dict(held=rows,metrics=dict(zip((CONTROL,*study.ARMS),metrics,strict=True)))


def select(jobs):
    refs=[study.OUT/"inputs.json",study.OUT/"parity.json",*[study.ckpt(s,a,study.UPDATES) for s in data.SEEDS for a in study.ARMS]]
    league.write_locked(study.OUT/"checkpoint-lock.json",{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    arms=(CONTROL,*study.ARMS);fixtures=matches()
    tasks=[(r,j,a,m) for r in fixtures for j in (0,1) for m in MODES for a in arms
           if not (m=="searched" and a==CONTROL) and not evalfile(m,a,r["index"],j).exists()]
    rng=np.random.default_rng(79230081);study.pool(play_one,[tasks[i] for i in rng.permutation(len(tasks))],jobs)
    rows=[];weights=data.read(league.OUT/"weights.json")["weights"]
    for r in fixtures:
        for j in (0,1):
            original=data.read(inc.trial_path("modalreply",r,j))
            scores={}
            for mode in MODES:
                batch=[]
                for a in arms:
                    g=original if a==CONTROL and mode=="searched" else data.read(evalfile(mode,a,r["index"],j))
                    assert all(g[k]==original[k] for k in ("sim","own","foe","seat","seed","lineup","opp_lineup"))
                    batch.append((1+g["reward"])/2)
                scores[mode]=batch
            rows.append(dict(**r,rep=j,sim=original["sim"],lineup=original["lineup"],opp_lineup=original["opp_lineup"],scores=scores))
    results={}
    for mode in MODES:
        rng=np.random.default_rng(79230082)
        avg=np.zeros(4);boot=np.zeros((20000,4));by_op={}
        for op,w in weights.items():
            cells=[np.mean([r["scores"][mode] for r in rows if r["index"]==f["index"]],0) for f in fixtures if f["op"]==op]
            x=np.stack(cells);avg+=w*x.mean(0);by_op[op]=dict(zip(arms,x.mean(0).tolist()))
            boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
        metrics={}
        for i,j in ((1,0),(2,0),(3,0),(2,1),(2,3),(1,3)):
            metrics[f"{arms[i]}_minus_{arms[j]}"]=dict(delta=float(avg[i]-avg[j]),interval=np.quantile(boot[:,i]-boot[:,j],[.025,.975]).tolist())
        results[mode]=dict(scores=dict(zip(arms,avg.tolist())),paired=metrics,by_opponent=by_op)
    searched=results["searched"]["scores"]
    assert np.isclose(searched[CONTROL],data.read(inc.OUT/"selection.json")["scores"]["modalreply"])
    best=max(study.ARMS,key=searched.get)
    selected=best if searched[best]-searched[CONTROL]>=.01 else None
    league.write_locked(study.OUT/"selection.json",dict(selected=selected,results=results,fixtures=rows,branches=branch_check()))
    print("searched",searched,"selected",selected,"proposal only",results["actor"]["scores"],flush=True)


def version(arm,s):
    refs=[study.OUT/"checkpoint-lock.json",study.OUT/"selection.json",study.ckpt(s,arm,study.UPDATES)]
    dest=study.OUT/"versions"/f"{arm}-{s}.json"
    league.write_locked(dest,{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    return dest


def league_game(job):
    arm,t=job
    if arm=="parent":return inc.ev.play(job)
    def factory(mode,s,own,foe,role,checkpoint=None):
        if role!="candidate":return data.context.ORIGINAL(mode,s,own,foe,role,checkpoint)
        return policy(s,arm,study.UPDATES,own,foe,"searched")
    with patch.object(league,"battle_policy",factory):league.play(t)


def report():
    stages=["lock","roots","parity",*[f"{p}{u}" for u in range(study.UPDATES) for p in ("collect","fit")],"select","screen"]
    codes={k:int((study.RUN/f"{k}.status").read_text()) for k in stages}
    assert all(v==0 for v in codes.values())
    selection=data.read(study.OUT/"selection.json");checked=data.read(study.OUT/"verified.json")
    audit={}
    for a in study.ARMS:
        for s in data.SEEDS:
            updates=[data.read(study.OUT/"updates"/a/f"{s}-{u+1}.json") for u in range(study.UPDATES)]
            eps=sum(r["episodes"] for r in updates)
            auxiliary=sum(r["counterfactual_outcomes"] for r in updates)
            assert eps+auxiliary==(128 if a==study.ARMS[2] else 1344)
            assert all(r["parameter_changes"]["encoder"]>0 and r["parameter_changes"]["head"]>0 for r in updates)
            audit[f"{a}-{s}"]=dict(episodes=eps,auxiliary=auxiliary,decisions=sum(r["decisions"] for r in updates))
    league.write_locked(study.OUT/"audit.json",dict(stages=codes,budgets=audit))
    md=["# PPO for the transformer that proposes a joint move","",
        "The auxiliary arm trained on 128 complete on-policy preview games and 1,216 matched terminal continuations per seed. The equal-outcome-budget control used 1,344 complete PPO games. The short PPO control used the same 128 online fixtures as the auxiliary arm. Every seed updated its final transformer block, contextual joint-command head and value baseline. The frozen opponent predictor, native preview, eight-by-eight three-turn search and leaf evaluator were shared across the three arms.","",
        "| Challenger | Proposal only, 128 games | With search, 128 games | Searched change vs incumbent, points [paired 95%] |","|---|---:|---:|---:|"]
    actor,search=[selection["results"][m] for m in ("actor","searched")]
    names=("Incumbent","Equal-budget terminal PPO","PPO with matched joint-command advantages","Short terminal PPO")
    for a,t in zip((CONTROL,*study.ARMS),names,strict=True):
        d=search["paired"].get(f"{a}_minus_{CONTROL}")
        effect="Reference" if not d else f"{100*d['delta']:+.2f} [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}]"
        md.append(f"| {t} | {actor['scores'][a]:.2%} | {search['scores'][a]:.2%} | {effect} |")
    d=search["paired"][f"{study.ARMS[1]}_minus_{study.ARMS[0]}"]
    md+=["",f"At the matched terminal-outcome budget, auxiliary joint-command training changed searched strength by {100*d['delta']:+.2f} points [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}]. Counterfactual continuations began from visited positions and used incumbent play after the measured command. Ordinary PPO played and sampled actions from preview. Total decision counts differ.",""]
    if checked["screen"]:
        q=checked["screen"];md.append(f"The promoted policy scored {q['weighted_score']:.2%} on all 640 frozen league games.")
    else:md.append("No challenger gained the one weighted point needed for promotion to the frozen league.")
    if checked["confirmation"]:md.append(f"The separate 1,280-game confirmation scored {checked['confirmation']['weighted_score']:.2%}.")
    md+=["","[Protocol](protocol.md) · [All training teams, opponents, starting seats, seeds and branch draw assignments](inputs.json) · [Training games and submitted fours](updates/) · [All validation pairings, lineups and scores](selection.json) · [Frozen league matrix](../sketch5-mb-contextual-reply-learning/team-matrices.json) · [Budget checks](audit.json) · [League verification](verified.json)"]
    (study.OUT/"README.md").write_text("\n".join(md)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("parity","select","screen","report"))
    ap.add_argument("--jobs",type=int,default=32);args=ap.parse_args();data.init()
    if args.stage=="parity":parity(args.jobs)
    elif args.stage=="select":select(args.jobs)
    elif args.stage=="report":report()
    else:
        arm=data.read(study.OUT/"selection.json")["selected"]
        with patch.object(league_eval,"OUT",study.OUT),patch.object(league_eval,"ARM",arm),patch.object(league_eval,"play",league_game),patch.object(league_eval,"version",version):
            league_eval.screen(args.jobs)

