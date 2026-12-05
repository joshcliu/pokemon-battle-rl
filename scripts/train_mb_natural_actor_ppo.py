"""Update the deployed contextual proposal head with on-policy PPO and paired natural returns."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

import mb_natural_actor_ppo as study

data,league=study.data,study.league


def aux_rows(seed,update):
    records=study.manifest()["rounds"][str(seed)][update]["roots"]
    bank=data.read(study.breadth.base.source.OUT/"natural.json")["outcomes"]
    reference=study.frozen(seed,study.ARMS[0],0)
    result=[]
    for r in records:
        i,k=r["index"],r["key"]
        assert not study.study.root(i)["validation"]
        f=data.load_gzip(study.rootfile(i))[k][seed]
        observed=np.asarray(bank[f"{i}-{k}"])[r["draws"]]
        assert observed.shape==(2,4)
        advantage=torch.tensor((observed-observed.mean(axis=1,keepdims=True)).mean(0),dtype=torch.float32)
        with torch.no_grad():
            z,_=reference([f])
            label=(z[0]+advantage/.20).softmax(0)
        result.append((f,label))
    return result


def fit(task):
    seed,arm,u=task
    dest=study.ckpt(seed,arm,u+1)
    if dest.exists():return
    model=study.load(seed,arm,u)
    last=list(model.encoder.pokemon_encoder.layers[-1].parameters())
    optimizer=torch.optim.Adam([{"params":last,"lr":2e-5},{"params":model.head.parameters(),"lr":8e-5},
                                {"params":model.value.parameters(),"lr":3e-4}],eps=1.e-5)
    if u:
        previous=torch.load(study.ckpt(seed,arm,u),map_location="cpu",weights_only=True)
        optimizer.load_state_dict(previous["optimizer"])
    n=study.CORE+304 if arm==study.ARMS[0] else study.CORE
    schedule=study.manifest()["rounds"][str(seed)][u]["games"][:n]
    episodes=[e for k in range(n//study.SHARD) for e in data.load_gzip(study.shardfile(seed,arm,u,k))]
    assert len(schedule)==len(episodes)==n
    assert all(all(e[k]==v for k,v in r.items()) for e,r in zip(episodes,schedule,strict=True))
    frames=[f for e in episodes for f in e["frames"]]
    actions=torch.tensor([a for e in episodes for a in e["actions"]])
    old=torch.tensor([p for e in episodes for p in e["old"]],dtype=torch.float32)
    adv=torch.from_numpy(np.concatenate([e["adv"] for e in episodes]))
    targets=adv+torch.tensor([v for e in episodes for v in e["values"]],dtype=torch.float32)
    opponents=[e["op"] for e in episodes for _ in e["frames"]]
    # Balance the terminal PPO objective independently of the archive's opponent mix.
    mix=data.read(league.OUT/"weights.json")["weights"]
    counts={op:opponents.count(op) for op in mix}
    weights=torch.tensor([mix[op]*len(frames)/counts[op] for op in opponents],dtype=torch.float32)
    adv=adv-(weights*adv).mean()
    adv=adv/((weights*adv.square()).mean().sqrt()+1e-8)
    with torch.no_grad():
        for subset in torch.arange(len(frames)).split(10):
            z,_=model([frames[j] for j in subset.tolist()])
            actual=Categorical(logits=z/study.TEMP).log_prob(actions[subset])
            torch.testing.assert_close(actual,old[subset],atol=.0004,rtol=.0001)
    aux=aux_rows(seed,u) if arm==study.ARMS[1] else []
    rng=torch.Generator().manual_seed(7923999+seed*17+u)
    aux_rng=torch.Generator().manual_seed(85092+seed+u)
    divergences=[];in_clip=[];aux_losses=[]
    initial={p:t.detach().clone() for p,t in model.named_parameters() if t.requires_grad}
    for epoch in range(2):
        blocks=torch.randperm(len(frames),generator=rng).tensor_split(8)
        label_batches=torch.randperm(len(aux),generator=aux_rng).tensor_split(8)
        for indices, labels in zip(blocks,label_batches,strict=True):
            optimizer.zero_grad()
            for ix in indices.split(10):
                z,v=model([frames[j] for j in ix.tolist()])
                dist=Categorical(logits=z/study.TEMP)
                diff=dist.log_prob(actions[ix])-old[ix]; ratio=diff.exp()
                pg=torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix])
                loss=(weights[ix]*(-pg+.5*(v-targets[ix]).square()-.002*dist.entropy())).sum()/len(indices)
                loss.backward()
                divergences.extend((ratio.detach()-1-diff.detach()).tolist())
                in_clip.extend((abs(ratio.detach()-1)>.2).tolist())
            if len(labels):
                xs,ys=zip(*[aux[j] for j in labels.tolist()],strict=True)
                z,_=model(xs)
                loss=-(torch.stack(ys)*z.log_softmax(1)).sum(1).mean()
                (.30*loss).backward()
                aux_losses.append(float(loss.detach()))
            torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True)
            optimizer.step()
    shifts={group:sum(float((t.detach()-initial[p]).square().sum()) for p,t in model.named_parameters()
                        if p in initial and p.startswith(group))**.5 for group in ("head","encoder","value")}
    assert shifts["head"]>0 and shifts["encoder"]>0 and all(np.isfinite(list(shifts.values())))
    fixtures=[{k:v for k,v in e.items() if k not in ("frames","old","values","adv","actions")} |
              {"decisions":len(e["frames"])} for e in episodes]
    metrics=dict(seed=seed,arm=arm,update=u+1,episodes=len(episodes),decisions=len(frames),counterfactual_boards=len(aux),
                 counterfactual_outcomes=8*len(aux),terminal_wins=sum(e["reward"]==1 for e in episodes),
                 mean_kl=float(np.mean(divergences)),clip_fraction=float(np.mean(in_clip)),parameter_changes=shifts,
                 auxiliary_cross_entropy=float(np.mean(aux_losses)) if aux_losses else None,fixtures=fixtures)
    league.write_locked(study.OUT/"updates"/arm/f"{seed}-{u+1}.json",metrics)
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(".tmp")
    torch.save(dict(seed=seed,arm=arm,update=u+1,model=model.state_dict(),optimizer=optimizer.state_dict()),tmp)
    tmp.replace(dest)
    print(arm,seed,u+1,len(frames),metrics["mean_kl"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--update",type=int,required=True,choices=range(study.UPDATES))
    ap.add_argument("--jobs",type=int,default=6)
    args=ap.parse_args()
    tasks=[(s,a,args.update) for s in data.SEEDS for a in study.ARMS if not study.ckpt(s,a,args.update+1).exists()]
    study.pool(fit,tasks,args.jobs)

