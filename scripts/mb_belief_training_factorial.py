"""Separate auxiliary opponent labels from the use of forecasts by the PPO action head."""
import argparse
import functools
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import train_mb_belief_action_ppo as original

play, net, exp, data, league = original.play, original.net, original.exp, original.data, original.league
NAME = "sketch5-mb-belief-training-factorial"
OUT, RUN = data.ROOT/"results"/NAME, data.ROOT/"runs"/NAME
TERMINAL, FULL, _ = exp.ARMS
LOSS, INPUT = "auxiliarylossonlyppo", "forecastinputonlyppo"
NEW = (LOSS, INPUT)
ARMS = ("incumbent", TERMINAL, LOSS, INPUT, FULL)
SOURCE_INPUTS, SOURCE_CKPT, SOURCE_LOAD, SOURCE_TRAJECTORY = exp.inputs, net.ckpt, net.load, play.rollout_path


def checkpoint(variant, seed, u):
    return SOURCE_CKPT(seed,FULL,0) if u==0 else RUN/"models"/variant/f"{seed}-{u}.pt"


def trajectory(variant,seed,u,k):
    return SOURCE_TRAJECTORY(seed,FULL,0,k) if u==0 else RUN/"rollouts"/variant/f"{seed}-{u}-{k}.pkl.gz"


@functools.lru_cache(maxsize=8)
def frozen(variant,seed,u):
    # scope() supplies the variant-specific load and checkpoint paths.
    return net.load(seed,FULL,u).eval().requires_grad_(False)


@contextmanager
def scope(variant):
    inputs=SOURCE_INPUTS()
    use_input=variant in (INPUT,"replicatefull")
    use_loss=variant in (LOSS,"replicatefull")
    assert variant in (*NEW,"replicatefull","replicateterminal")
    def load(seed, arm, step):
        model=SOURCE_LOAD(seed,arm,step)
        if not use_input:
            execute=model.forward
            model.forward=lambda batch,_use:execute(batch,False)
        return model
    with ExitStack() as ctx:
        def replace(obj,attr,value):
            ctx.enter_context(patch.object(obj,attr,value))
        replace(exp,"OUT",OUT/variant)
        replace(exp,"inputs",lambda:inputs)
        replace(net,"ckpt",lambda seed,arm,u:checkpoint(variant,seed,u))
        replace(net,"load",load)
        replace(net,"frozen",lambda seed,arm,u:frozen(variant,seed,u))
        replace(play,"rollout_path",lambda seed,arm,u,k:trajectory(variant,seed,u,k))
        if not use_loss:
            # The actor still backpropagates through forecast probabilities when use_input=True.
            replace(net,"likelihood",lambda joint,y:joint.new_zeros(()))
        yield


def fit_one(t):
    seed,variant,u=t
    with scope(variant):
        original.fit((seed,FULL,u))


def rollout(t):
    seed,v,u,k=t
    with scope(v):
        play.rollout((seed,FULL,u,k))


def policy(seed,arm,own,foe,audit):
    if arm in NEW:
        with scope(arm):
            return play.policy(seed,FULL,exp.UPDATES,own,foe)
    return play.policy(seed,arm,exp.UPDATES,own,foe)


def new_matrix():
    earlier=exp.inputs()["matrix"]+exp.data.fixture_bank()+exp.data.old.pick_fixtures()
    earlier+=data.read(exp.games.OUT/"inputs.json")["matrix"]+data.read(exp.previous.OUT/"inputs.json")["matrix"]
    seen={tuple(sorted((r["own"],r["foe"]))) for r in earlier}
    dev=data.read(league.v1.OUT/"development.json");reserve=data.read(league.v1.OUT/"rosters.json")
    blocked=set(exp.inputs()["training_teams"]+dev["a"]+dev["b"]+reserve["test_a"]+reserve["test_b"])
    banned={league.v1.filehash(data.ROOT/k) for k in blocked}
    quotas=dict(zip(league.OPPONENTS,(2,2,2,5,5),strict=True))
    cells={(s,o):[] for s in data.SEEDS for o in league.OPPONENTS}
    for i in range(810000,1250000,8):
        own,foe,_,op,seed,_,held=exp.previous.fixture(i)
        pair=tuple(sorted((own,foe)))
        if not held or own==foe or pair in seen or len(cells[seed,op])>=quotas[op]:
            continue
        assert all(k not in blocked and league.v1.filehash(data.ROOT/k) not in banned for k in pair)
        cells[seed,op].append((i,own,foe));seen.add(pair)
        if sum(map(len,cells.values()))==64:break
    assert sum(map(len,cells.values()))==64
    rows=[]
    for (seed,op),group in cells.items():
        for source,a,b in group:
            index=len(rows)//2
            for direction,(own,foe) in enumerate(((a,b),(b,a))):
                rows.append(dict(index=index,direction=direction,source=source,seed=seed,op=op,own=own,foe=foe,
                                 sim=1567500000+index*41+direction,seat=("p1","p2")[(index+seed+direction)%2]))
    return rows


def lock():
    paths=[Path(__file__),Path(original.__file__),Path(play.__file__),Path(net.__file__),OUT/"protocol.md",
           exp.OUT/"inputs.json",exp.OUT/"ppo-inputs.json",exp.OUT/"checkpoint-lock.json"]
    assert int((exp.RUN/"ppo.status").read_text())==0
    hashes=data.read(exp.OUT/"ppo-inputs.json")
    for f in (Path(original.__file__),Path(play.__file__),Path(net.__file__)):
        assert hashes[str(f.relative_to(data.ROOT))]==league.v1.filehash(f)
    league.write_locked(OUT/"inputs.json",dict(matrix=new_matrix(),training_teams=exp.inputs()["training_teams"],
                    rounds=exp.inputs()["rounds"],hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in paths}))


def parity():
    result={}
    for variant,reference in (("replicatefull",FULL),("replicateterminal",TERMINAL)):
        fit_one((2,variant,0))
        target=torch.load(SOURCE_CKPT(2,reference,1),map_location="cpu",weights_only=True)["model"]
        got=torch.load(checkpoint(variant,2,1),map_location="cpu",weights_only=True)["model"]
        assert target.keys()==got.keys()
        for k in target:
            torch.testing.assert_close(got[k],target[k],rtol=1e-5,atol=1e-7)
        result[reference]=max(float((got[k]-target[k]).abs().max()) for k in target if target[k].numel())
    league.write_locked(OUT/"parity.json",dict(seed=2,update=1,max_parameter_difference=result))
    print(result,flush=True)


def drive(jobs):
    import drive_mb_natural_actor_recovery as runner
    filename=Path(__file__).name
    for k in ("lock","parity"):
        runner.stage(RUN,k,filename,k)
    for u in range(exp.UPDATES):
        if u:
            runner.stage(RUN,"collect"+str(u),filename,"collect","--update",u,"--jobs",jobs)
        runner.stage(RUN,"fit"+str(u),filename,"fit","--update",u,"--jobs",6)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("lock","parity","fit","collect","drive"));p.add_argument("--update",type=int,default=0);p.add_argument("--jobs",type=int,default=36)
    a=p.parse_args();data.init()
    if a.stage=="drive":drive(a.jobs)
    elif a.stage=="lock":lock()
    elif a.stage=="parity":parity()
    elif a.stage=="fit":exp.pool(fit_one,[(s,v,a.update) for s in data.SEEDS for v in NEW],a.jobs)
    else:
        assert a.update>0
        tasks=[(s,v,a.update,k) for k in range(exp.GAMES//4) for s in data.SEEDS for v in NEW]
        exp.pool(rollout,[t for t in tasks if not trajectory(t[1],t[0],t[2],t[3]).exists()],a.jobs)

