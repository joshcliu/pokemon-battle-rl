"""Matched outcome PPO with optional public opponent prediction and paired branch advantages."""
import argparse
import functools
import json
from pathlib import Path

import numpy as np
import torch

import mb_belief_actor_play as play

net,exp,data,league=play.net,play.exp,play.data,play.league


def aux_data(s,u):
    outcomes=data.read(exp.actor.breadth.base.source.OUT/"natural.json")["outcomes"]
    selected=exp.actor.manifest()["rounds"][str(s)][u]["roots"]
    rows=[]
    for r in selected:
        i,k=r["index"],r["key"]
        state=data.load_gzip(play.rootpath(i))[k][s]
        returns=np.asarray(outcomes[f"{i}-{k}"])[r["draws"]]
        assert returns.shape==(2,4)
        adv=(returns-returns.mean(1,keepdims=True)).mean(0)
        teacher=torch.softmax(torch.tensor(state["base"])+torch.tensor(adv,dtype=torch.float32)/.20,0)
        rows.append((state,teacher))
    assert len(rows)==38
    return rows


def fit(task):
    s,arm,u=task;dest=net.ckpt(s,arm,u+1)
    if dest.exists():return
    model=net.load(s,arm,u).eval()
    parameters=list(model.named_parameters())
    slow=[p for name,p in parameters if not name.startswith(("individual","score","value","ally_kind"))]
    fast=[p for name,p in parameters if name.startswith(("individual","score","value","ally_kind"))]
    optimizer=torch.optim.Adam([dict(params=slow,lr=.00015),dict(params=fast,lr=.001)],eps=1e-5)
    if u:
        optimizer.load_state_dict(torch.load(net.ckpt(s,arm,u),map_location="cpu",weights_only=True)["optimizer"])
    episodes=[ep for k in range(exp.GAMES//4) for ep in data.load_gzip(play.rollout_path(s,arm,u,k))]
    schedule=exp.inputs()["rounds"][str(s)][u]
    assert len(episodes)==len(schedule)==64 and all(all(ep[k]==v for k,v in g.items()) for ep,g in zip(episodes,schedule,strict=True))
    rows=[r for g in episodes for r in g["rows"]]
    actions=torch.tensor([r["k"] for r in rows]);old=torch.tensor([r["old"] for r in rows])
    advantage=torch.tensor([r["adv"] for r in rows]);target=torch.tensor([r["target"] for r in rows])
    supervised=torch.as_tensor(np.stack([r["y"] for r in rows]))
    ops=[ep["op"] for ep in episodes for _ in ep["rows"]]
    weights=data.read(league.OUT/"weights.json")["weights"]
    importance=torch.tensor([weights[o]*len(ops)/ops.count(o) for o in ops],dtype=torch.float32)
    assert torch.isclose(importance.mean(),torch.tensor(1.))
    advantage-=torch.mean(importance*advantage)
    advantage/=torch.mean(importance*advantage.square()).sqrt()+1e-8
    use=arm!=exp.ARMS[0]
    frames=[r["frame"] for r in rows]
    with torch.no_grad():
        for ix in torch.arange(len(rows)).split(32):
            z,_,_=model(net.batch([frames[k] for k in ix.tolist()]),use)
            lp=z.log_softmax(-1)[torch.arange(len(ix)),actions[ix]]
            torch.testing.assert_close(lp,old[ix],rtol=1e-4,atol=2.5e-5)
    aux=aux_data(s,u) if arm==exp.ARMS[2] else []
    reference=[v.detach().clone() for v in model.score.parameters()]
    gen=torch.Generator().manual_seed(509875+s+u*13)
    ag=torch.Generator().manual_seed(84312+s+u*19)
    metrics=dict(kl=[],clip=[],posterior_loss=[],paired_loss=[])
    for epoch in range(4):
        order=torch.randperm(len(rows),generator=gen).tensor_split(8)
        sub=torch.randperm(len(aux),generator=ag).tensor_split(8)
        for ix,ib in zip(order,sub,strict=True):
            optimizer.zero_grad()
            for block in ix.split(32):
                b=net.batch([frames[k] for k in block.tolist()]);z,v,joint=model(b,use)
                lp=z.log_softmax(-1);logs=lp[torch.arange(len(block)),actions[block]]
                diff=logs-old[block];ratio=diff.exp();adv=advantage[block]
                entropy=-(lp.exp()*lp.masked_fill(~torch.isfinite(lp),0)).sum(1)
                pg=torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv)
                loss=(importance[block]*(-pg+.5*(target[block]-v).square()-.003*entropy)).sum()/len(ix)
                if use:
                    l=net.likelihood(joint,supervised[block])
                    loss+=.15*l*len(block)/len(ix);metrics["posterior_loss"].append(float(l.detach()))
                loss.backward()
                metrics["kl"].extend((ratio.detach()-1-diff.detach()).tolist())
                metrics["clip"].extend((abs(ratio.detach()-1)>.2).tolist())
            if len(ib):
                f,y=zip(*[aux[j] for j in ib.tolist()],strict=True)
                z,_,_=model(net.batch(f),True)
                l=-(torch.stack(y)*z.log_softmax(-1)).sum(1).mean()
                (.30*l).backward();metrics["paired_loss"].append(float(l.detach()))
            torch.nn.utils.clip_grad_norm_(model.parameters(),.75,error_if_nonfinite=True)
            optimizer.step()
    shift=float(sum((p.detach()-r).square().sum() for p,r in zip(model.score.parameters(),reference,strict=True)).sqrt())
    assert shift>0 and np.isfinite(shift)
    report=dict(arm=arm,seed=s,update=u+1,episodes=len(episodes),decisions=len(rows),searches=sum(r["searched"] for r in rows),
             paired_boards=len(aux),paired_outcomes=8*len(aux),score_parameter_shift=shift,
             metrics={k:float(np.mean(v)) if v else None for k,v in metrics.items()},
             fixtures=[{k:v for k,v in ep.items() if k!="rows"} for ep in episodes])
    league.write_locked(exp.OUT/"updates"/arm/f"{s}-{u+1}.json",report)
    net.save_model(dest,model,seed=s,arm=arm,update=u+1,optimizer=optimizer.state_dict())
    print("fit",arm,s,u+1,len(rows),report["metrics"],flush=True)


def drive(jobs):
    import drive_mb_natural_actor_recovery as runner
    for st in ("data","forecast","roots","identity"):
        assert int((exp.RUN/f"{st}.status").read_text())==0,st
    refs=[Path(__file__),Path(play.__file__),Path(net.__file__),Path(exp.__file__),exp.OUT/"inputs.json",exp.OUT/"parity.json",
          exp.OUT/"public-examples.json",data.ROOT/"simulator/belief_ppo_reply.cjs",*[net.initial(s) for s in data.SEEDS]]
    league.write_locked(exp.OUT/"ppo-inputs.json",{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    for u in range(exp.UPDATES):
        runner.stage(exp.RUN,f"collect{u}","mb_belief_actor_play.py","collect","--update",u,"--jobs",jobs)
        runner.stage(exp.RUN,f"fit{u}","train_mb_belief_action_ppo.py","fit","--update",u,"--jobs",6)
        assert all(net.ckpt(s,a,u+1).is_file() for s in data.SEEDS for a in exp.ARMS)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("fit","drive"));p.add_argument("--update",type=int,default=0);p.add_argument("--jobs",type=int,default=32)
    args=p.parse_args();data.init()
    if args.stage=="fit":exp.pool(fit,[(s,a,args.update) for s in data.SEEDS for a in exp.ARMS],args.jobs)
    else:drive(args.jobs)

