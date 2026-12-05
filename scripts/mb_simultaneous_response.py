"""Learn a simultaneous, prior-regularized response rule from measured terminal wins."""
import argparse
import functools
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_forecast_joint_credit as previous
import mb_learned_horizon as horizon

exp, data, league, inc = previous.exp, previous.data, previous.league, previous.inc
NAME="sketch5-mb-simultaneous-response"
RUN,OUT=data.ROOT/"runs"/NAME,data.ROOT/"results"/NAME
ARMS=("fixedreplymatrix","strategicreplymatrix")
TEMP=.08
TILTS=(0,4,8,16)


@functools.lru_cache(maxsize=1)
def helper():
    original=inc.helper("modalreply").read_text()
    src=json.dumps(str(data.ROOT/"simulator/league_reply_decode.cjs"))
    lib=json.dumps(str(data.ROOT/"simulator/simultaneous_reply.cjs"))
    changes=[
        (src+').choose(b,choices,key,uniform,"modal")',lib+').choose(b,choices,belief.strategicRank)'),
        ('const key=input.key+"-"+rep;\n    const belief=input.beliefs[rep];',
         'const group=[0,0,2,3,2,5,5,7][rep];\n    const key=input.key+"-"+group;\n    const belief={...input.beliefs[group],strategicRank:[0,1,0,0,1,0,1,0][rep]};\n    require('+lib+').start();'),
        ('if(leaves.length===input.orders.length)worlds.push(leaves);',
         'if(leaves.length===input.orders.length){worlds.push(leaves);require('+lib+').finish(rep,group,learned);}')
    ]
    assert 'rep%4!==3 && learnedReply' in original
    for a,b in changes:
        assert original.count(a)==1,a
        original=original.replace(a,b)
    dst=RUN/"paired-world-helper.cjs";tmp=dst.with_suffix(f".{os.getpid()}.pending")
    tmp.write_text(original);tmp.replace(dst)
    return dst


@functools.lru_cache(maxsize=1)
def service():
    import atexit
    import subprocess
    import selectors
    # The audit service already implements the protocol for returning per-world metadata.
    src=(data.ROOT/"simulator/belief_reply_audit_engine.cjs").read_text()
    assert src.count('./belief_reply_residual.cjs')==1
    engine=RUN/"paired-engine.cjs"
    archived=json.dumps(str(data.ROOT/"simulator/league_reply_features.cjs"))
    decoder=json.dumps(str(data.ROOT/"simulator/simultaneous_reply.cjs"))
    src=src.replace('"./league_reply_features.cjs"',archived).replace('"./belief_reply_residual.cjs"',decoder)
    tmp=engine.with_suffix(f".{os.getpid()}.pending");tmp.write_text(src);tmp.replace(engine)
    s=object.__new__(data.Service)
    s.proc=subprocess.Popen([data.node_binary(),str(engine),str(data.CACHE/"showdown"),str(helper())],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
    s.ready=selectors.DefaultSelector();s.ready.register(s.proc.stdout,selectors.EVENT_READ)
    s.response_model=None;s.loaded="unset";s.collect=True;s.last=None;s.check=False
    atexit.register(s.close)
    return s


def softmax(x):
    p=np.exp(x-x.max());return p/p.sum()


def solve(worlds,meta,gap,tilt):
    n=len(meta)
    assert 0<n<=8 and len(worlds)==n and len({v["rep"] for v in meta})==n
    weighted=np.ones(n)/n
    blocks=[]
    for group in sorted({item["group"] for item in meta}):
        ix=[i for i,v in enumerate(meta) if v["group"]==group]
        assert len(ix)<=2
        if len(ix)!=2:
            continue
        a,b=[meta[k]["reply"] for k in ix]
        if a is None or b is None or a["key"]==b["key"]:
            continue
        mass=np.array([a["mass"],b["mass"]]);prior=mass/mass.sum()
        weighted[ix]=len(ix)/n*prior
        blocks.append((ix,prior))
    def enemy(pi):
        w=weighted.copy()
        for ix,prior in blocks:
            q=worlds[ix] @ pi
            w[ix]=len(ix)/n*softmax(np.log(prior)-tilt*q)
        return w
    nominal=weighted@worlds+gap
    pi=softmax(nominal/TEMP)
    if tilt and blocks:
        # Damped mutual soft best responses, with an explicit fixed-point check.
        for _ in range(400):
            goals=softmax((enemy(pi)@worlds+gap)/TEMP)
            err=abs(goals-pi).max()
            if err<1e-7:break
            pi+=.15*(goals-pi)
        assert err<1e-6,err
    w=enemy(pi)
    assert np.isclose(w.sum(),1.) and np.isfinite(w).all()
    return w@worlds+gap,float(abs(w-weighted).sum()/2)


def policy(seed,own,foe,choose):
    with patch.object(data,"service",service):
        parent=data.policy(seed,own,foe,inc.ev.gate.fitted(seed),collect=True)
    def act(m,v,raw):
        def select(*args):
            old=exp.actor.ei.backed_up_values;payload={}
            def leaf(worlds,beta,depth):
                single=np.stack([old([w],beta,depth) for w in worlds])
                payload["surface"]=single@horizon.BASE
                return single.mean(0)
            with patch.object(exp.actor.ei,"backed_up_values",leaf):
                res=data.ORIGINAL_PLANNER(*args)
            if res["ids"] is None:
                return res
            Q=payload["surface"];meta=service().last[0]
            np.testing.assert_allclose(Q.mean(0),res["values"],atol=1e-10)
            return choose(res,Q,meta)
        with patch.object(league,"plan",select):
            return parent(m,v,raw)
    return act


def rootfile(i):return RUN/"surfaces"/f"{i}.json"


@torch.no_grad()
def root(i):
    if rootfile(i).exists():return
    r=exp.actor.study.root(i);m=data.Match(independent=True);results={}
    league.league_opponent(m,r["op"],r["own"],r["foe"])
    try:
        for key,board in r["boards"].items():
            m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
            assert (m.lineup,m.opponent.lineup)==(r["lineup"],r["opp_lineup"])
            for step in board["prefix"]:m.battle.step(step["choices"])
            assert exp.actor.study.cross.replay.observation(m)==board["digest"]
            def capture(res,Q,meta):
                actions=res["pairs"][list(res["ids"])].tolist()
                idx=[actions.index(a) for a in board["actions"]]
                gap=np.asarray(res["gap"])
                cells={}
                for t in TILTS:
                    score,moved=solve(Q,meta,gap,t)
                    cells[str(t)]=dict(choice=int(score[idx].argmax()),scores=score[idx].tolist(),opponent_moved=moved)
                results[key]=dict(actions=actions,indices=idx,worlds=meta,values=Q.tolist(),gap=gap.tolist(),cells=cells)
                return res
            chosen=policy(r["seed"],r["own"],r["foe"],capture)(m,m.view,data.batch_obs(m.obs()))
            if key not in results:
                # Paired determinizations can leave too few common worlds for search.
                k=board["actions"].index(chosen) if chosen in board["actions"] else None
                results[key]=dict(fallback=True,cells={str(t):dict(choice=k,opponent_moved=0.) for t in TILTS})
    finally:m.battle.close()
    league.write_locked(rootfile(i),results)


def lock():
    paths=[Path(__file__),OUT/"protocol.md",data.ROOT/"simulator/simultaneous_reply.cjs",helper(),
           data.ROOT/"simulator/belief_reply_audit_engine.cjs",exp.OUT/"inputs.json",exp.actor.study.OUT/"matrix.json",
           exp.actor.breadth.base.source.OUT/"natural.json"]
    league.write_locked(OUT/"inputs.json",dict(fixtures=data.read(exp.actor.study.OUT/"matrix.json"),
                   full_games=exp.inputs()["matrix"],hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in paths}))


def rows():
    bank=data.read(exp.actor.breadth.base.source.OUT/"natural.json")["outcomes"]
    result=[]
    for r in data.read(OUT/"inputs.json")["fixtures"]:
        if not r["boards"]:continue
        for k,b in data.read(rootfile(r["index"])).items():
            win=np.array(bank[f"{r['index']}-{k}"]).mean(0)
            result.append(dict(index=r["index"],key=k,op=r["op"],seed=r["seed"],held=r["validation"],
                               own=r["own"],foe=r["foe"],q=win.tolist(),cells=b["cells"],fallback=b.get("fallback",False)))
    return result


def fit():
    from train_mb_forecast_joint_credit import fitting_weights
    fit=[r for r in rows() if not r["held"]];assert len(fit)==155
    fit=[r for r in fit if r["cells"]["0"]["choice"] is not None]
    scores=np.array([[r["q"][r["cells"][str(t)]["choice"]] for t in TILTS] for r in fit])
    choices={}
    for seed in data.SEEDS:
        w=fitting_weights(fit,seed).numpy()
        wins=w@scores;best=int(wins.argmax())
        choices[seed]=dict(tilt=TILTS[best],values=wins.tolist(),measured=len(fit))
    league.write_locked(OUT/"models.json",choices)


def validation():
    models=data.read(OUT/"models.json");held=[r for r in rows() if r["held"]]
    assert len(held)==64
    unmeasured=[r for r in held if r["cells"]["0"]["choice"] is None]
    held=[r for r in held if r["cells"]["0"]["choice"] is not None]
    for r in held:
        fixed=r["cells"]["0"];strategic=r["cells"][str(models[str(r["seed"])]["tilt"])]
        a,b=[c["choice"] for c in (fixed,strategic)]
        qa,qb=r["q"][a],r["q"][b];base=r["q"][0]
        r["v"]=[qa-base,qb-base,qb-qa,float(a!=b),strategic["opponent_moved"]]
    metrics=dict(zip(("fixed","strategic","strategic_minus_fixed","changed","opponent_moved"),previous.tactics.paired(held),strict=True))
    advance=any(m["tilt"]>0 for m in models.values()) and all(metrics[k]["mean"]>1e-12 for k in ("strategic","strategic_minus_fixed"))
    league.write_locked(OUT/"branches.json",dict(metrics=metrics,advance=advance,held=held,unmeasured_fallbacks=unmeasured))
    print(models,metrics,advance,flush=True)


def report():
    res=data.read(OUT/"branches.json");m=res["metrics"];models=data.read(OUT/"models.json")
    assert all(int((RUN/f"{k}.status").read_text())==0 for k in ("lock","roots","fit","validation"))
    lines=["# Do our opponents respond strategically to our move distribution?", "",
      "We used eight world slots to estimate the payoffs of the same eight allied commands against alternative opposing replies. Six slots formed three pairs with shared teams and randomness. Two slots retained the heuristic opponent. The strategic rule tilted the reply probabilities toward worse outcomes for our mixed policy, paying a penalty for moving away from the public prior. The same opposing distribution applied to every candidate allied move.",
      "",f"Training on {models[str(data.SEEDS[0])]['measured']} measured positions selected inverse temperatures {', '.join(str(models[str(s)]['tilt']) for s in data.SEEDS)} for seeds 2–5. Zero keeps the original probabilities within a paired world.", "",
      "| Held-out comparison | Change in greedy terminal win score, points [95%] |","|---|---:|"]
    for label,k in (("Fixed probabilities vs original incumbent","fixed"),("Strategic response vs original incumbent","strategic"),("Strategic vs fixed, identical simulations","strategic_minus_fixed")):
        d=m[k];lo,hi=d["interval"];lines.append(f"| {label} | {100*d['mean']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] |")
    lines+=["",f"The strategic calculation changed the selected move on {m['changed']['mean']:.2%} of measured positions relative to fixed probabilities. The comparison covered {len(res['held'])} of 64 held-out boards, each with eight matched terminal draws for four commands. The intervals resample complete fixtures within each of the two champion opponents."]
    if res["advance"]:
        lines+=["","The strategic policy passed the branch gate for the full-game evaluation."]
    else:
        lines+=["","The strategic policy missed the branch gate for the full-game evaluation."]
    lines+=["","[Locked protocol](protocol.md) · [Exact fixtures and roster assignments](inputs.json) · [Fitted temperatures](models.json) · [Held-out moves and terminal scores](branches.json)"]
    (OUT/"README.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("lock","roots","fit","validation","report"));p.add_argument("--jobs",type=int,default=12)
    a=p.parse_args();data.init()
    if a.stage=="roots":
        ids=[r["index"] for r in data.read(OUT/"inputs.json")["fixtures"] if r["boards"]]
        exp.pool(root,ids,a.jobs)
    else:
        {"lock":lock,"fit":fit,"validation":validation,"report":report}[a.stage]()

