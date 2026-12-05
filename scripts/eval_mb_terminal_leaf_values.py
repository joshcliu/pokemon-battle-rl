"""Keep all eight incumbent proposals fixed and change only the learned simulated leaf values."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import eval_mb_ppo_alternative_moves as expanded
import train_mb_terminal_leaf_values as train

study,data,league,ei=train.study,train.data,train.league,train.study.ei
OUT,RUN=study.OUT,study.RUN
ARMS=(study.ORIGINAL,study.LINEAR,study.BENCH)


def policy(s,arm,own,foe,audit):
    ref=study.parent.base.previous.reply.policy(s,study.ORIGINAL,own,foe,audit)
    if arm==study.ORIGINAL:return ref
    m=train.model(arm,s)
    if not m["mix"]:return ref
    @torch.no_grad()
    def act(match,view,raw):
        def plan(*args):
            saved={}
            def backed(worlds,beta,depth):
                assert depth==3
                p=study.pack(worlds,beta,extras=arm==study.BENCH)
                q=np.where(p["terminal"]>=0,p["terminal"],1/(1+np.exp(-p["z"]))).mean(0)
                saved["reference"]=q@train.DEPTH
                return train.predict(p,m)
            with patch.object(ei,"backed_up_values",backed):r=data.ORIGINAL_PLANNER(*args)
            if r["ids"] is not None:
                audit["search"]=audit.get("search",0)+1
                i=int((saved["reference"]+r["gap"]).argmax());j=int((r["values"]+r["gap"]).argmax())
                audit["changed"]=audit.get("changed",0)+int(i!=j)
            return r
        with patch.object(league,"plan",plan):return ref(match,view,raw)
    return act


def path(r,a):
    if a==ARMS[0]:return expanded.path(r,a)
    return RUN/"games"/a/f"{r['index']}-{r['direction']}.json"


def game(t):
    with patch.object(study.exp.games,"RUN",RUN),patch.object(study.exp.games,"policy",policy):study.exp.games.game(t)


def play(jobs):
    files=[Path(__file__),OUT/"fitting.json",OUT/"branches.json",study.parent.OUT/"inputs.json",
           *[train.checkpoint(a,s) for a in ARMS[1:] for s in data.SEEDS]]
    league.write_locked(OUT/"game-lock.json",{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files})
    rows=data.read(study.parent.OUT/"inputs.json")["matrix"]
    todo=[(r,a) for r in rows for a in ARMS[1:] if not path(r,a).exists()]
    idx=np.random.default_rng(810662).permutation(len(todo));study.exp.pool(game,[todo[i] for i in idx],jobs)


def select():
    rows=[]
    for r in data.read(study.parent.OUT/"inputs.json")["matrix"]:
        g=[data.read(path(r,a)) for a in ARMS]
        assert all(x[k]==g[0][k] for x in g for k in (*r,"lineup","opp_lineup"))
        for j,a in enumerate(ARMS[1:],1):
            if not train.model(a,r["seed"])["mix"]:assert g[0]["digest"]==g[j]["digest"]
        rows.append(dict(**r,lineup=g[0]["lineup"],opp_lineup=g[0]["opp_lineup"],scores=[x["score"] for x in g],audit=[x["audit"] for x in g]))
    mean=np.zeros(3);boot=np.zeros((24000,3));by={};rng=np.random.default_rng(70562780)
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        group=[r for r in rows if r["op"]==op];pairs=[]
        for k in sorted({r["index"] for r in group}):
            a,b=sorted([r for r in group if r["index"]==k],key=lambda r:r["direction"])
            assert a["own"]==b["foe"] and a["foe"]==b["own"] and a["seed"]==b["seed"]
            pairs.append(np.mean([a["scores"],b["scores"]],0))
        x=np.array(pairs);mean+=w*x.mean(0);by[op]=x.mean(0).tolist()
        boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    paired={}
    for i,j,tag in ((1,0,"linear"),(2,0,"bench"),(2,1,"extra")):
        paired[tag]=dict(delta=float(mean[i]-mean[j]),interval=np.quantile(boot[:,i]-boot[:,j],[.025,.975]).tolist(),
                 improved=sum(r["scores"][i]>r["scores"][j] for r in rows),worsened=sum(r["scores"][i]<r["scores"][j] for r in rows))
    k=int(mean[1:].argmax())+1
    league.write_locked(OUT/"selection.json",dict(selected=ARMS[k] if mean[k]>=mean[0]+.01-1e-12 else None,
                      order=ARMS,scores=dict(zip(ARMS,mean.tolist(),strict=True)),by_opponent=by,paired=paired,fixtures=rows))
    print(mean,flush=True)


def version(a,s):
    files=[OUT/"game-lock.json",OUT/"selection.json",train.checkpoint(a,s)]
    f=OUT/"versions"/f"{a}-{s}.json";league.write_locked(f,{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files});return f


def benchmark(job):
    a,t=job
    if a=="parent":return study.parent.base.labels.inc.ev.play(job)
    def factory(mode,s,own,foe,role,checkpoint=None):
        if role=="candidate":return policy(s,a,own,foe,{})
        return data.context.ORIGINAL(mode,s,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):league.play(t)


def screen(jobs):
    gate=study.exp.games.gate
    with patch.object(gate,"OUT",OUT),patch.object(gate,"ARM",data.read(OUT/"selection.json")["selected"]),patch.object(gate,"version",version),patch.object(gate,"play",benchmark):
        gate.screen(jobs)


def report():
    s=data.read(OUT/"selection.json");v=data.read(OUT/"verified.json");br=data.read(OUT/"branches.json")
    bs=data.read(OUT/"features.json");count=data.read(study.parent.OUT/"returns.json")["games"]
    states={k:int((RUN/f"{k}.status").read_text()) for k in ("features","fit","games","select","screen")}
    assert all(x==0 for x in states.values())
    def ci(x,k):
        lo,hi=x["interval"];return f"{100*x[k]:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
    md=["# Learning search leaf values from actual terminal outcomes","",
        f"All {len(bs)} boards were replayed. On {sum(r['used'] for r in bs)} boards, every measured move completed all eight public simulated worlds. The source experiment completed {count:,} natural terminal continuations. Only four draws per fitting action trained the new features and set their mixing weights.","",
        "| Leaf evaluator | Weighted score on 128 full games | Paired change vs parent, points [95%] | Held-board terminal gain, points [95%] |","|---|---:|---:|---:|"]
    for i,(a,title) in enumerate(zip(ARMS,("Frozen 23 features","Recalibrated 23 features","Recalibrated features plus reserve matchups"),strict=True)):
        k=("","linear","bench")[i]
        md.append(f"| {title} | {s['scores'][a]:.2%} | {ci(s['paired'][k],'delta') if i else 'Reference'} | {ci(br['held'][k],'mean') if i else 'Reference'} |")
    md+=["",f"Adding reserve matchup features beyond recalibration changed full-game score by {ci(s['paired']['extra'],'delta')} points. The full-game comparison uses the original eight proposals and actual native fours in every arm.",
         "","| Seed | Mixing weight for original features | Mixing weight with reserve features |","|---:|---:|---:|"]
    for seed in data.SEEDS:md.append(f"| {seed} | {train.model(ARMS[1],seed)['mix']} | {train.model(ARMS[2],seed)['mix']} |")
    md+=["",f"The selected leaf evaluator scored {v['screen']['weighted_score']:.2%} on 640 frozen league games." if v["screen"] else "Neither learned leaf evaluator cleared the one-point threshold for a frozen league run."]
    if v["confirmation"]:md+=["",f"Independent 1,280-game confirmation scored {v['confirmation']['weighted_score']:.2%}."]
    md+=["","[Protocol](protocol.md) · [Exact teams and fours](../sketch5-mb-ppo-alternative-moves/team-matrix.md) · [All full-game results](selection.json) · [Independent terminal draws](branches.json) · [League audit](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    league.write_locked(OUT/"audit.json",dict(stages=states,seeds=list(data.SEEDS),games=len(s["fixtures"])*3,boards=sum(r["used"] for r in bs)))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("games","select","screen","report"));p.add_argument("--jobs",type=int,default=30)
    a=p.parse_args();data.init()
    if a.stage=="games":play(a.jobs)
    elif a.stage=="select":select()
    elif a.stage=="screen":screen(a.jobs)
    else:report()

