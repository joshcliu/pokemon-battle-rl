"""Score the informed joint teacher against real terminal outcomes on exactly the same moves."""
import argparse
import functools
import json
import multiprocessing
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_crossed_allies as study
import mb_reply_information as information
import train_mb_crossed_allies as fit

data,league=study.data,study.league
NAME="sketch5-mb-crossed-reply-information"
RUN,OUT=data.ROOT/"runs"/NAME,data.ROOT/"results"/NAME
ALPHAS=(0.,.25,.5,1.)


def helper(seed):
    source=study.incumbent.helper("modalreply").read_text()
    with patch.object(information,"RUN",RUN):
        informed=information.helper().read_text()
    start=informed.index("    let known=false;")
    end=informed.index("    if(!learned &&",start)
    line="    const learned=rep%4!==3 && learnedReply(b,belief,key);\n"
    assert source.count(line)==1
    text=source.replace(line,informed[start:end])
    text+="\nreplyFeatures.setModel("+json.dumps(study.incumbent.ev.gate.fitted(seed))+");\n"
    path=RUN/f"informed-{seed}.cjs"
    temp=path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(text);temp.replace(path)
    return path


_services={}
def backend(seed):
    if seed not in _services:
        for item in _services.values():item.close()
        _services.clear()
        path=RUN/f"informed-{seed}.cjs"
        with patch.object(information,"helper",lambda:path):_services[seed]=information.Service()
    return _services[seed]


def file(i):return RUN/"games"/f"{i}.json"


@torch.no_grad()
def collect(r):
    i=r["index"];dest=file(i)
    if dest.exists():return
    saved=study.root(i)
    own,foe,seat,op,seed,sim=(saved[k] for k in ("own","foe","seat","op","seed","sim"))
    service=backend(seed)
    with patch.object(league,"backend",lambda kind,role:service if role=="candidate" else data.SEEN_BASE(kind,role)):
        actor=data.context.policy(seed,own,foe,"heuristic")
    m=data.Match(independent=True);league.league_opponent(m,op,own,foe)
    scores=[]
    try:
        for key,board in saved["boards"].items():
            m.reset(own,foe,sim,seat,preview="native")
            assert (m.lineup,m.opponent.lineup)==(saved["lineup"],saved["opponent_lineup"])
            for step in board["prefix"]:m.battle.step(step["choices"])
            assert m.battle.turn==board["turn"] and study.replay.observation(m)==board["digest"]
            raw=data.batch_obs(m.obs());cmd=None;old=np.array(board["scores"])
            if m.battle.needs_action(m.foe):
                copies=[]
                for rngseed in (300201,900109):
                    torch.manual_seed(rngseed);m.opponent.generator.manual_seed(rngseed)
                    copies.append(m.opponent.order(m.battle.players[m.foe]))
                assert copies[0]==copies[1]
                cmd=copies[0]
            outcomes=[];used=offered=0
            for visible in (False,True):
                service.command=cmd if visible else None
                service.used=service.offered=0
                pick={}
                def capture(*args):
                    res=data.ORIGINAL_PLANNER(*args)
                    if res["ids"] is not None:
                        actions=res["pairs"][res["ids"]].tolist()
                        assert actions==board["shortlist"]
                        pick["values"]=(res["values"]+res["gap"])[board["ids"]].tolist()
                    return res
                with patch.object(league,"plan",capture):actor(m,m.view,raw)
                if not visible:
                    np.testing.assert_allclose(pick["values"],old,atol=1e-9)
                else:used,offered=service.used,service.offered
                outcomes.append(pick.get("values",old.tolist()))
            scores.append(dict(index=i,key=key,op=op,held=r["validation"],command=cmd,used=used,offered=offered,
                               public=outcomes[0],teacher=outcomes[1],turn=m.battle.turn))
    finally:m.battle.close()
    league.v1.save(dest,{**r,"sim":sim,"lineup":saved["lineup"],"opponent_lineup":saved["opponent_lineup"],"rows":scores})


def effects(items,held):
    rng=np.random.default_rng(79205211)
    estimate=np.zeros(len(ALPHAS));boot=np.zeros((16000,len(ALPHAS)));changed=np.zeros(len(ALPHAS),int)
    for op in league.OPPONENTS[-2:]:
        groups=defaultdict(list)
        for row in items:
            if row["held"]!=held or row["op"]!=op:continue
            y=row["returns"];p=np.asarray(row["public"]);t=np.asarray(row["teacher"])
            choices=[int(np.flatnonzero(z>=z.max()-1e-9)[0]) for a in ALPHAS for z in [p+a*(t-p)]]
            assert choices[0]==0
            changed+=np.asarray(choices)!=0
            groups[row["index"]].append(y[choices]-y[0])
        z=np.array([np.mean(v,axis=0) for v in groups.values()])
        estimate+=.5*z.mean(0);boot+=.5*z[rng.integers(len(z),size=(len(boot),len(z)))].mean(1)
    return [dict(alpha=a,delta=estimate[k],changed=int(changed[k]),
                 interval=np.quantile(boot[:,k],[.025,.975]).tolist()) for k,a in enumerate(ALPHAS)]


def run(jobs):
    RUN.mkdir(parents=True,exist_ok=True)
    refs=[Path(__file__),OUT/"protocol.md",study.OUT/"inputs.json",study.OUT/"fit.json",
          *[helper(seed) for seed in data.SEEDS]]
    league.write_locked(OUT/"inputs.json",{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    cases=study.fixtures()
    todo=[r for r in cases if not file(r["index"]).exists()]
    with ProcessPoolExecutor(jobs,mp_context=multiprocessing.get_context("spawn"),initializer=study.initialize) as pool:
        futures=[pool.submit(collect,r) for r in todo]
        for n,f in enumerate(as_completed(futures),1):
            f.result()
            if n%32==0 or n==len(todo):print(n,"/",len(todo),flush=True)
    y={(r["index"],r["key"]):r["outcomes"].mean(0) for r in fit.dataset()}
    games=[data.read(file(r["index"])) for r in cases]
    items=[dict(r,returns=y[r["index"],r["key"]]) for g in games for r in g["rows"]]
    assert len(items)==len(y)==244
    fit_metrics=effects(items,False);held=effects(items,True)
    alpha=int(np.argmax([m["delta"] for m in fit_metrics]))
    h=held[-1];best=held[alpha]
    result=dict(fitting=fit_metrics,validation=held,selected=best,fixtures=games)
    league.write_locked(OUT/"verified.json",result)
    def delta(v):return f"{100*v['delta']:+.2f} points [{100*v['interval'][0]:+.2f}, {100*v['interval'][1]:+.2f}]"
    md=["# Does knowing the opposing order identify better allied moves?","",
        f"Giving the modal-reply planner the opponent’s actual simultaneous order changed its choice on {h['changed']}/70 validation positions and changed eventual branch win probability by {delta(h)} relative to the ordinary planner. Both chose among the same four allied commands with eight measured terminal draws apiece.",
        "",f"Choosing the strength of the informed forecast on the 174 fitting positions selected {best['alpha']:.2f}. This changed the held-out branch win probability by {delta(best)}.",
        "","Every original score for the measured moves was reproduced from the original public observation. The actual opponent order is available only in this training diagnostic. Both opponents were the archived champions. These positions, native fours, simulator draws and terminal outcomes are shared with the four-action study. The result measures the value of extra information under the existing three-turn forecast.",
        "","[Locked protocol](protocol.md) · [Exact teams, lineups, opposing orders and paired intervals](verified.json) · [Original terminal outcomes and full-game league comparison](../sketch5-mb-crossed-allies/README.md)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--jobs",type=int,default=18)
    args=ap.parse_args();data.init();run(args.jobs)

