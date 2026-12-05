"""A small on-policy PPO challenge to the frozen league on training-only teams."""
import argparse
import copy
import functools
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from mb_benchmark_league import OPPONENTS, OUT, RUN, ROOT, league_opponent, policy, v1, write_locked
from mb_joint_mechanics_ppo import joint, options
from mb_rollout_branches import pairing
from vgc_posttrain import Match

SEED = 2
UPDATES = 3
GAMES_PER_OPPONENT = 8
GAMES = len(OPPONENTS)*GAMES_PER_OPPONENT
TEMP = 0.70
PILOT = RUN/"ppo-pilot"
REPORT = OUT/"ppo-pilot"

def checkpoint(update):
    return PILOT/f"update-{update}.pt"

def save_state(path,body):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(body,tmp)
    tmp.replace(path)

@functools.lru_cache(maxsize=1)
def snapshot(update):
    model=copy.deepcopy(policy(SEED,2))
    if update:
        model.load_state_dict(torch.load(checkpoint(update),map_location="cpu",weights_only=True)["model"])
    return model.eval().requires_grad_(False)

def fixtures():
    held=json.loads((v1.OUT/"rosters.json").read_text())
    dev=json.loads((v1.OUT/"development.json").read_text())
    excluded=dev["a"]+dev["b"]+held["test_a"]+held["test_b"]
    blocked={Path(p).stem for p in excluded}
    hashes={v1.filehash(ROOT/p) for p in excluded}
    tasks=[]
    for g in range(GAMES*UPDATES):
        update,k=divmod(g,GAMES)
        own,foe,side=pairing(SEED,12_000+g)
        if (k//len(OPPONENTS))%2:
            own,foe=foe,own
        assert all(Path(p).stem not in blocked and v1.filehash(ROOT/p) not in hashes for p in (own,foe))
        tasks.append(dict(update=update,index=k,own=own,foe=foe,side=side,opponent=OPPONENTS[k%len(OPPONENTS)],
                          sim=1_120_000_000+g))
    return tasks

@torch.no_grad()
def rollout(task):
    update=task["update"]
    dest=PILOT/f"rollouts-{update}"/f'{task["index"]}.pt'
    if dest.exists():return
    model=snapshot(update)
    match=Match()
    league_opponent(match,task["opponent"],task["own"],task["foe"])
    match.reset(task["own"],task["foe"],task["sim"],task["side"],preview="native")
    torch.manual_seed(task["sim"]+700_000_000)
    frames=[]; actions=[]; logps=[]; values=[]
    while True:
        frame=options(model.base,match.obs(),match.view,SEED)
        dist,val,ids=joint(model,[frame],TEMP)
        index=dist.sample()
        frames.append(frame)
        actions.append(int(index))
        logps.append(float(dist.log_prob(index)))
        values.append(float(val))
        done,reward=match.step(ids[0,index.item()].tolist())
        if done:break
    save_state(dest,dict(frames=frames,actions=actions,old=logps,values=values,reward=reward,
                         model_update=update,opponent=task["opponent"],sim=task["sim"]))

def update_model(update,model,opt,mixture):
    frames=[]; actions=[]; old=[]; advantages=[]; targets=[]; weights=[]; rewards=[]
    groups={op:[] for op in OPPONENTS}
    for i in range(GAMES):
        episode=torch.load(PILOT/f"rollouts-{update}"/f"{i}.pt",map_location="cpu",weights_only=False)
        assert episode["model_update"]==update
        value=episode["values"]
        adv=np.zeros(len(value))
        carry=0.
        for j in reversed(range(len(value))):
            next_value=value[j+1] if j+1<len(value) else 0.
            r=episode["reward"] if j==len(value)-1 else 0.
            carry=r+next_value-value[j]+.95*carry
            adv[j]=carry
        frames.extend(episode["frames"])
        actions.extend(episode["actions"])
        old.extend(episode["old"])
        advantages.extend(adv)
        targets.extend(adv+value)
        weights.extend([len(OPPONENTS)*mixture[episode["opponent"]]]*len(value))
        rewards.append(episode["reward"])
        groups[episode["opponent"]].append(episode["reward"])
    act=torch.tensor(actions)
    oldlog,adv,y,w=[torch.tensor(x,dtype=torch.float32) for x in (old,advantages,targets,weights)]
    w=w/w.mean()
    adv=adv-(adv*w).mean()
    adv=adv/((adv.square()*w).mean().sqrt()+1e-8)
    # A fresh rollout wave must match the pre-update parameters, including action masking.
    with torch.no_grad():
        for ids in torch.arange(len(frames)).split(32):
            dist,_,_=joint(model,[frames[i] for i in ids.tolist()],TEMP)
            torch.testing.assert_close(dist.log_prob(act[ids]),oldlog[ids],atol=1e-4,rtol=1e-4)
    ratios=[]
    gen=torch.Generator().manual_seed(79021+update)
    for _ in range(2):
        for ids in torch.randperm(len(frames),generator=gen).split(32):
            dist,pred,_=joint(model,[frames[i] for i in ids.tolist()],TEMP)
            ratio=(dist.log_prob(act[ids])-oldlog[ids]).exp()
            pg=torch.minimum(ratio*adv[ids],ratio.clamp(.8,1.2)*adv[ids])
            loss=(w[ids]*(-pg+.5*(pred-y[ids]).square()-.002*dist.entropy())).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],.5,error_if_nonfinite=True)
            opt.step()
            ratios.extend(ratio.detach().tolist())
    return dict(update=update+1,episodes=GAMES,decisions=len(frames),wins=rewards.count(1),draws=rewards.count(0),
                clip_fraction=float(np.mean(np.abs(np.array(ratios)-1)>.2)),
                per_opponent_wins={op:vs.count(1) for op,vs in groups.items()})

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--jobs",type=int,default=12)
    args=ap.parse_args()
    torch.set_num_threads(1)
    schedule=fixtures()
    mixture=json.loads((OUT/"weights.json").read_text())["weights"]
    write_locked(REPORT/"training-protocol.json",dict(seed=SEED,updates=UPDATES,episodes_per_opponent_per_update=8,
                 schedule=schedule,weights=mixture,temperature=TEMP,gamma=1,gae_lambda=.95,ppo_clip=.2,epochs=2,
                 lr=.0001,value_coefficient=.5,entropy_coefficient=.002,clip_grad_norm=.5,minibatch=32,
                 source=v1.filehash(Path(__file__)),reference=v1.filehash(ROOT/"runs/sketch5-mb-expert-iteration/round-2/policy-2.pt")))
    model=copy.deepcopy(policy(SEED,2)).eval().requires_grad_(False)
    for layer in [model.base.action_net,model.base.value_net,*[expert[-1] for expert in model.experts]]:
        layer.requires_grad_(True)
    opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=1e-4,eps=1e-5)
    logs=[]
    for u in range(UPDATES):
        if checkpoint(u+1).exists():
            state=torch.load(checkpoint(u+1),map_location="cpu",weights_only=True)
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            logs.append(state["metrics"])
            continue
        with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn")) as pool:
            list(pool.map(rollout,schedule[u*GAMES:(u+1)*GAMES]))
        metrics=update_model(u,model,opt,mixture)
        save_state(checkpoint(u+1),dict(seed=SEED,model=model.state_dict(),optimizer=opt.state_dict(),metrics=metrics))
        logs.append(metrics)
        print(metrics,flush=True)
    v1.save(REPORT/"training.json",dict(updates=logs,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
             final_checkpoint_sha256=v1.filehash(checkpoint(UPDATES))))

if __name__=="__main__":
    main()
