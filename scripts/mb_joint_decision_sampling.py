"""Compare proposer-selected and jointly informative training turns in identical games."""
import argparse
import struct
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_coupled_executed_moves as parent

old, data, league, s = parent.old, parent.data, parent.league, parent.s
NAME = "sketch5-mb-joint-decision-sampling"
OUT, RUN = data.ROOT / "results" / NAME, data.ROOT / "runs" / NAME


def lock():
    source = data.read(parent.OUT / "inputs.json")["training"]
    chosen = []
    for k in data.SEEDS:
        for op in league.OPPONENTS:
            group = sorted((r for r in source if r["seed"] == k and r["op"] == op),
                           key=lambda r: s.digest("joint-sampling-games",r["index"]))
            chosen += group[:5 if op in league.OLD else 2]
    assert len(chosen)==64
    refs = [Path(__file__),OUT/"protocol.md",parent.OUT/"inputs.json",Path(parent.__file__)]
    league.write_locked(OUT/"inputs.json",dict(training=chosen,hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs}))


def boardpath(i):
    return RUN/"boards"/f"{i}.pkl.gz"


def targetpath(i):
    return RUN/"targets"/f"{i}.json"


def replay(r,verify=False):
    i=r["index"]
    dest=boardpath(i)
    if dest.exists() and not verify:
        return
    episode=data.load_gzip(old.episode_path(old.BRANCH,0,i))
    m=data.Match()
    league.league_opponent(m,r["op"],r["own"],r["foe"])
    player=old.Player(r["seed"],old.BRANCH,0,r["own"],r["foe"],{},np.random.default_rng(r["sim"]+74651))
    source_base=player.base
    source_options=old.options
    source_plan=parent.native.NATIVE_PLAN
    seen=[]
    menu=[]
    def capture_options(seed,view,pairs,ids,z):
        offers,x=source_options(seed,view,pairs,ids,z)
        menu.extend(pairs[o].tolist() for o in offers)
        return offers,x
    def traced(*args):
        values={}
        def capture(*inputs):
            result=source_plan(*inputs)
            if result["ids"] is not None:
                values.update((tuple(result["pairs"][idx].tolist()),float(v)) for idx,v in zip(result["ids"],result["values"],strict=True))
            return result
        with patch.object(parent.native,"NATIVE_PLAN",capture):
            action=source_base(*args)
        seen.append((np.asarray(action).tolist(),values))
        return action
    player.base=traced
    m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
    torch.manual_seed(r["sim"]+700000000)
    best,picked,j,permitted=b"",None,0,0
    while True:
        raw=m.obs()
        seen.clear()
        menu.clear()
        with patch.object(old,"options",capture_options):
            action,record=player.act(m,m.view,data.batch_obs(raw),True)
        if record:
            frame=episode["frames"][j]
            chosen=record["chosen"]
            assert chosen==frame["chosen"] and len(menu)==len(seen)==3
            np.testing.assert_array_equal([a==action for a in record["actions"]],frame["matches"])
            np.testing.assert_allclose(record["x"],frame["x"],rtol=1e-5,atol=1e-5)
            order=[chosen,*[k for k in range(3) if k!=chosen]]
            menus=[None]*3
            features=[None]*3
            for k,(physical,values) in zip(order,seen,strict=True):
                assert physical==record["actions"][k]
                a=tuple(physical)
                choices=[tuple(p) for p in menu[k] if tuple(p)!=a and tuple(p) in values]
                alt=a
                if choices and a in values:
                    candidate=max(choices,key=values.get)
                    if values[candidate]>=values[a]-.025:
                        alt=candidate
                phi=s.ei.mechanics(m.view,torch.tensor([a,alt])).astype(np.float32).clip(-3,3)
                gap=np.clip((values.get(alt,0.)-values.get(a,0.))*10.,-2.,2.)
                features[k]=np.r_[phi[1]-phi[0],phi[1],gap,values.get(a,.5)-.5,min(m.view.turn,12)/6.-1.,1.].astype(np.float32)
                menus[k]=[physical,list(alt)]
            if j==episode["board"]["frame"]:
                assert data.old.digest(raw)==episode["board"]["digest"] and m.battle.input_log[2:]==episode["board"]["prefix"]
            effects={None if a==b else (tuple(a),tuple(b)) for a,b in menus}
            if len(effects)>1:
                permitted+=1
                key=s.digest("joint-sampling-turn",i,j)
                if key>best:
                    picked=dict(frame=j,digest=data.old.digest(raw),prefix=m.battle.input_log[2:].copy(),
                                turn=m.battle.turn,actions=menus,p=record["x"],c=np.stack(features))
                    best=key
            j+=1
        done,reward=m.step(action)
        if done:
            break
    assert j==len(episode["frames"]) and reward==episode["reward"]
    assert (m.lineup,m.opponent.lineup)==(r["lineup"],r["opp_lineup"])
    value=dict(index=i,permitted=permitted,eligible=j,board=picked)
    if dest.exists():
        stored=data.load_gzip(dest)
        assert all(value[k]==stored[k] for k in ("index","permitted","eligible"))
        assert (picked is None)==(stored["board"] is None)
        if picked is not None:
            assert all(picked[k]==stored["board"][k] for k in ("frame","turn","digest","actions","prefix"))
            for key in ("p","c"):
                np.testing.assert_allclose(picked[key],stored["board"][key],rtol=1e-5,atol=1e-5)
    else:
        data.save_gzip(dest,value)


def endings(r):
    i=r["index"]
    if targetpath(i).exists():
        return
    board=data.load_gzip(boardpath(i))["board"]
    if board is None:
        league.write_locked(targetpath(i),dict(index=i,draws=None,extra=0))
        return
    source=data.load_gzip(parent.board_path(i))
    if board["digest"]==source["digest"] and board["frame"]==data.load_gzip(old.episode_path(old.BRANCH,0,i))["board"]["frame"]:
        assert board["actions"]==source["actions"]
        original=data.read(parent.target_path(i))
        league.write_locked(targetpath(i),dict(index=i,draws=original["draws"],extra=0))
        return
    with patch.object(data.old.probe,"RUN",s.RUN):
        m=data.old.probe.branch_match.__wrapped__()
    extra=0
    draws=[]
    try:
        m.opponent=s.players()[1]
        league.league_opponent(m,r["op"],r["own"],r["foe"])
        player=old.Player(r["seed"],old.BRANCH,0,r["own"],r["foe"],{})
        for d in range(3):
            key=s.digest("onpolicy-credit-ending",0,i,board["frame"],d)
            seed=int.from_bytes(key[8:12],"little")
            scores={}
            for menu in board["actions"]:
                for a in menu:
                    if tuple(a) in scores:
                        continue
                    m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
                    assert (m.lineup,m.opponent.lineup)==(r["lineup"],r["opp_lineup"])
                    for t in board["prefix"]:
                        m.battle.step(t["choices"])
                    assert data.old.digest(m.obs())==board["digest"] and m.battle.turn==board["turn"]
                    m.requests=len(board["prefix"])
                    m.battle._call(dict(op="reseed",seed=list(struct.unpack("<4H",key[:8]))))
                    torch.manual_seed(seed)
                    m.opponent.generator.manual_seed(seed)
                    player.rng=np.random.default_rng(seed)
                    done,reward=m.step(a)
                    while not done:
                        done,reward=m.step(player.act(m,m.view,data.batch_obs(m.obs()))[0])
                    scores[tuple(a)]=(1+reward)/2
                    extra+=1
            draws.append([[scores[tuple(a)] for a in opt] for opt in board["actions"]])
        league.write_locked(targetpath(i),dict(index=i,draws=draws,extra=extra))
    finally:
        m.battle.close()


def metrics(board, draws):
    if board is None:
        return dict(available=False,different=False,interaction=False,held_gain=0.)
    y=np.asarray(draws)
    effects=y[:,:,1]-y[:,:,0]
    held=[]
    for d in range(3):
        choose=np.delete(effects,d,axis=0).mean(0)>0
        held.append(np.exp(old.LOG_PRIOR)@(effects[d]*choose))
    return dict(available=any(a!=b for a,b in board["actions"]),
                different=bool(np.any(effects.mean(0)!=0)),interaction=bool(np.ptp(effects.mean(0))>0),
                held_gain=float(np.mean(held)))


def report(rows):
    records=[]
    for r in rows:
        i=r["index"]
        saved=data.load_gzip(boardpath(i))
        b=saved["board"]
        q=data.read(targetpath(i))
        original=metrics(data.load_gzip(parent.board_path(i)),data.read(parent.target_path(i))["draws"])
        targeted=metrics(b,q["draws"])
        records.append(dict(index=i,seed=r["seed"],op=r["op"],own=r["own"],foe=r["foe"],lineup=r["lineup"],opp_lineup=r["opp_lineup"],
             original=original,targeted=targeted,permitted=saved["permitted"],eligible=saved["eligible"],turn=b["turn"] if b else None,extra=q["extra"]))
    w=data.read(league.OUT/"weights.json")["weights"]
    rates=np.zeros(2);bootstrap=np.zeros((16000,2));rng=np.random.default_rng(456134)
    for op,wt in w.items():
        x=np.array([[v[k]["held_gain"] for k in ("original","targeted")] for v in records if v["op"]==op])
        rates+=wt*x.mean(0)
        bootstrap+=wt*x[rng.integers(len(x),size=(len(bootstrap),len(x)))].mean(1)
    ci=np.quantile(bootstrap[:,1]-bootstrap[:,0],[.025,.975]).tolist()
    md=["# A training sampler that looks for interaction between the heads","",
        f"Both rules used the same {len(records)} native fitting games and submitted fours. The replay checks reproduced every sampled action equivalence class and terminal result. The second sampler found an eligible turn in {sum(v['turn'] is not None for v in records)} games and used {sum(v['extra'] for v in records)} extra matched native continuations.", "",
        "| Sampling rule | Games with an available override | Games with a nonzero three-draw chooser outcome difference | Games where the chooser’s gain depended on the shortlist | Held-draw value of choosing, weighted points |","|---|---:|---:|---:|---:|"]
    for j,(k,title) in enumerate((("original","Proposer can change fallback"),("targeted","Conditional effect differs across shortlists"))):
        stats=[sum(v[k][t] for v in records) for t in ("available","different","interaction")]
        md.append("| "+" | ".join([title,*map(str,stats),f"{100*rates[j]:+.2f}"])+" |")
    md+=["",f"Choosing on two native draws and scoring on the third estimates the opportunity for a state-specific chooser. The sampling change moved that estimate by {100*(rates[1]-rates[0]):+.2f} points [{100*ci[0]:+.2f}, {100*ci[1]:+.2f}]. A missing eligible turn contributes zero. This sample is conditioned on games that supplied an original proposer-training board. Measuring feedback density cannot establish a full-game win-rate gain.","",
        "[All team pairings, submitted fours and outcomes](sampling.json) · [Protocol](protocol.md) · [Full-game joint-training comparison](../"+parent.NAME+"/README.md)"]
    league.write_locked(OUT/"sampling.json",dict(fixtures=records,rates=rates.tolist(),paired_interval=ci))
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("lock","replay","ends","report"))
    parser.add_argument("--jobs",type=int,default=18)
    args=parser.parse_args()
    data.init()
    if args.stage=="lock":
        lock()
    else:
        rows=data.read(OUT/"inputs.json")["training"]
        if args.stage=="report":
            report(rows)
        else:
            worker,path=(replay,boardpath) if args.stage=="replay" else (endings,targetpath)
            s.old.exp.pool(worker,[r for r in rows if not path(r["index"]).exists()],args.jobs)
            assert all(path(r["index"]).exists() for r in rows)

