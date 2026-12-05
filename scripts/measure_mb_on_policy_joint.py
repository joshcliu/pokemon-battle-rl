"""Measure the terminal teacher on the joint commands actually considered along deployed trajectories."""
import argparse
import hashlib
import json
import multiprocessing
import struct
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_joint_search_value as calibration
import measure_mb_continuation_credit as probe
import measure_mb_shortlist_credit as old
from vgc_posttrain import Match,batch_obs,players

NAME="sketch5-mb-on-policy-joint-probe"
RUN=probe.league.ROOT/"runs"/NAME
OUT=probe.league.ROOT/"results"/NAME


def read(path):
    return json.loads(path.read_text())


def select(actions,values,actual):
    acts=list(map(tuple,actions))
    top=acts.index(tuple(actual))
    rank=sorted(range(len(acts)),key=lambda k:(-values[k],k))
    assert values[top]>=max(values)-1e-8
    l,r=acts[top]
    rectangles=[]
    for left,(a,b) in enumerate(acts):
        if a==l or b!=r:continue
        for right,(c,d) in enumerate(acts):
            if c!=l or d==r or (a,d) not in acts:continue
            both=acts.index((a,d))
            rectangles.append((min(values[k] for k in (left,right,both)),[top,left,right,both]))
    if rectangles:return max(rectangles,key=lambda x:x[0])[1],True
    return [top]+[k for k in rank if k!=top][:3],False


def observation(match):
    raw=match.obs()
    return hashlib.sha256(raw["observation"].tobytes()+raw["action_mask"].tobytes()).hexdigest()


@torch.no_grad()
def root(spec):
    i,j=spec
    dest=RUN/"roots"/f"{i}.json"
    if dest.exists():return
    own,foe,seat,op,seed,sim,_=probe.data.fixture(i)
    original=probe.read(i)["rows"][j]
    searched=probe.league.battle_policy("heuristic",seed,own,foe,"candidate")
    match=Match()
    probe.league.league_opponent(match,op,own,foe)
    match.reset(own,foe,sim,seat,preview="native")
    torch.manual_seed(sim+700_000_000)
    saved=None
    for request in range(original["request"]+1):
        captured={}
        def capture(*args):
            out=calibration.PLAN(*args)
            captured.update(out)
            return out
        with patch.object(probe.league,"plan",capture):
            act=searched(match,match.view,batch_obs(match.obs()))
        ids=captured["ids"]
        if ids is not None and len(ids)>=4:
            acts=captured["pairs"][ids].tolist()
            ix,rectangle=select(acts,captured["values"]+captured["gap"],act)
            choices=[acts[k] for k in ix]
            saved=dict(id=i,own=Path(own).stem,foe=Path(foe).stem,seat=seat,sim=sim,seed=seed,op=op,
                request=request,original_request=original["request"],turn=match.battle.turn,
                lineup=match.lineup,opp_lineup=match.opponent.lineup,prefix=match.battle.input_log[2:].copy(),
                digest=observation(match),actions=choices,rectangle=rectangle,
                orders=[probe.expert.text_choice(match.view,p).removeprefix("/choose ") for p in choices])
        if request==original["request"] or match.step(act)[0]:break
    if saved is None:raise ValueError(f"No qualifying public decision on fixture {i}")
    probe.league.v1.save(dest,saved)


@torch.no_grad()
def simulate(job):
    i,draw=job
    dest=RUN/"terminal"/f"{i}-{draw}.json"
    if dest.exists():return
    r=read(RUN/"roots"/f"{i}.json")
    own,foe,seat,op,seed,sim,_=probe.data.fixture(i)
    play=probe.league.battle_policy("heuristic",seed,own,foe,"candidate")
    with patch.object(probe,"RUN",RUN):m=probe.branch_match()
    m.opponent=players()[1]
    probe.league.league_opponent(m,op,own,foe)
    key=hashlib.sha256(f"deployed-credit-{sim}-{r['original_request']}-{draw}".encode()).digest()
    endings=[]
    for action in r["actions"]:
        m.reset(own,foe,sim,seat,preview="native")
        assert [m.lineup,m.opponent.lineup]==[r["lineup"],r["opp_lineup"]]
        for step in r["prefix"]:m.battle.step(step["choices"])
        assert m.battle.turn==r["turn"] and observation(m)==r["digest"]
        m.battle._call(dict(op="reseed",seed=list(struct.unpack("<4H",key[:8]))))
        m.opponent.generator.manual_seed(sim+2250031+draw*153321)
        done,reward=m.step(action)
        while not done:done,reward=m.step(play(m,m.view,batch_obs(m.obs())))
        endings.append((reward+1)/2)
    probe.league.v1.save(dest,dict(id=i,draw=draw,endings=endings))


def advantage(y):
    a,b=y[:3].mean(0),y[3:].mean(0)
    return .5*((b[a.argmax()]-b[0])+(a[b.argmax()]-a[0]))


def finish(specs):
    results=[]
    for i,j in specs:
        r=read(RUN/"roots"/f"{i}.json")
        actual=np.array([read(RUN/"terminal"/f"{i}-{d}.json")["endings"] for d in range(6)])
        assert actual.shape==(6,4)
        orig=read(calibration.RUN/"rows-v2"/f"{i}.json")
        ref=read(old.RUN/"rows"/f"{i}.json")
        ix,rectangle=select(orig["actions"],orig["base"],orig["actual"])
        old_actions=[orig["actions"][k] for k in ix]
        old_outcomes=np.array([ref["terminal"][ref["actions"].index(p)] for p in old_actions]).T
        on=advantage(actual);off=advantage(old_outcomes)
        results.append({k:v for k,v in r.items() if k!="prefix"}|dict(terminal=actual.tolist(),sampled_actions=old_actions,
            sampled_rectangle=rectangle,sampled_outcomes=old_outcomes.tolist(),deployed_gain=on,sampled_gain=off))
    weights=read(probe.league.OUT/"weights.json")["weights"]
    rng=np.random.default_rng(718493)
    estimate=np.zeros(3)
    boot=np.zeros((20000,3))
    for op,w in weights.items():
        x=np.array([[r["deployed_gain"],r["sampled_gain"],r["deployed_gain"]-r["sampled_gain"]] for r in results if r["op"]==op])
        estimate+=w*x.mean(0)
        boot+=w*x[rng.choice(len(x),size=(len(boot),len(x)))].mean(1)
    metrics={k:dict(gain=float(estimate[n]),paired_95=np.quantile(boot[:,n],[.025,.975]).tolist()) for n,k in enumerate(("searched_roots","sampled_roots","difference"))}
    out=dict(fixtures=results,positions=len(results),new_terminal_games=len(results)*24,
        searched_rectangles=sum(r["rectangle"] for r in results),sampled_rectangles=sum(r["sampled_rectangle"] for r in results),
        at_requested_decision=sum(r["request"]==r["original_request"] for r in results),metrics=metrics)
    probe.league.v1.save(OUT/"comparison.json",out)
    print({k:v for k,v in out.items() if k!="fixtures"},flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("roots","terminal"))
    ap.add_argument("--jobs",type=int,default=12)
    args=ap.parse_args()
    probe.init()
    with patch.object(probe,"RUN",RUN):bridge=probe.write_bridge()
    specs=read(probe.OUT/"inputs.json")["cases"]
    files=(OUT/"protocol.md",Path(__file__),bridge,old.OUT/"results.json",calibration.OUT/"inputs-v2.json")
    probe.league.write_locked(OUT/"inputs.json",dict(fixtures=specs,hashes={str(f.relative_to(probe.league.ROOT)):probe.league.v1.filehash(f) for f in files}))
    jobs=specs if args.stage=="roots" else [(i,d) for d in range(6) for i,j in specs]
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=probe.init) as pool:
        for k,_ in enumerate(pool.map(root if args.stage=="roots" else simulate,jobs),1):
            if k%10==0:print(k,"/",len(jobs),flush=True)
    if args.stage=="terminal":finish(specs)


if __name__=="__main__":main()

