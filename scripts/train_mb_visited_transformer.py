"""Fit the final actor transformer block on matched terminal returns and apply it to joint commands."""
import argparse
import copy
import functools
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

import mb_contextual_credit as contextual
import mb_grounded_joint as grounded
import mb_pair_policy as parent
import mb_tactical_trust as trust
import mb_visited_transformer_data as data
from vgc_posttrain import batch_obs

ARMS=("sampledtransformer","visitedtransformer")
SOURCE=dict(zip(ARMS,data.PATHS,strict=True))
SEARCH_TEMP=8.
GAIN=6.
EPOCHS=16
ORIGINAL=data.league.battle_policy


class JointStudent(nn.Module):
    def __init__(self,seed,forecast_dim):
        super().__init__()
        self.encoder=copy.deepcopy(data.probe.expert.policy(seed,2).base.pi_features_extractor)
        self.encoder.requires_grad_(False)
        self.encoder.pokemon_encoder.layers[-1].requires_grad_(True)
        self.command=contextual.ContextualPair(self.encoder)
        self.after_search=nn.Sequential(nn.Linear(2*forecast_dim+2,64),nn.Tanh(),nn.Linear(64,1))
        nn.init.zeros_(self.after_search[-1].weight)
        nn.init.zeros_(self.after_search[-1].bias)
        self.eval()

    def commands(self,obs,actions,phi):
        tokens=contextual.contextual(self.encoder,obs)
        return self.command(tokens,obs,actions,phi,self.encoder)

    def searched(self,q,x,base,valid):
        norm=valid.sum(1,keepdim=True).clamp_min(1)
        centered=x-(x*valid[:,:,None]).sum(1,keepdim=True)/norm[:,:,None]
        base_delta=base-(base*valid).sum(1,keepdim=True)/norm
        features=torch.cat((x,centered,q[:,:,None],base_delta[:,:,None]),dim=2)
        return q+self.after_search(features).squeeze(-1)


def checkpoint(seed,arm):
    return data.RUN/"models"/f"{arm}-{seed}.pt"


@functools.lru_cache(maxsize=8)
def trained(seed,arm):
    ck=torch.load(checkpoint(seed,arm),map_location="cpu",weights_only=True)
    assert (ck["arm"],ck["seed"])==(arm,seed)
    model=JointStudent(seed,ck["forecast_dim"])
    model.load_state_dict(ck["model"])
    return model.requires_grad_(False).eval()


def modify(base,q):
    q=np.asarray(q,np.float64)
    limit,_=trust.bounded(base,q)
    scale=min(GAIN,limit)
    return np.asarray(base)+scale*q


def best(logits,default):
    return int(default if logits[default]>=logits.max()-1e-9 else logits.argmax())


def actor_action(model,seed,raw,view,default=None):
    pairs,lp=parent.ARCHIVED_DISTRIBUTION(data.probe.expert.policy(seed,2),raw)
    if len(pairs)==1:return pairs[0].tolist()
    phi=data.probe.expert.mechanics(view,pairs).astype(np.float32)
    q=model.commands(raw["observation"],pairs[None],torch.from_numpy(phi)[None])[0].numpy()
    base=lp.numpy()+phi@data.probe.expert.fitted(seed)
    if default is None:reference=int(base.argmax())
    else:reference=pairs.tolist().index(list(default))
    return pairs[best(modify(base,q),reference)].tolist()


def policy(seed,own,foe,mode,arm):
    model=trained(seed,arm)
    ordinary=ORIGINAL(mode,seed,own,foe,"candidate")
    @torch.no_grad()
    def choose(match,view,obs):
        if mode=="actor":return actor_action(model,seed,obs,view)
        def rerank(transformer,raw,board,s,prior,beta):
            original,record=data.search_value.capture(transformer,raw,board,s,prior,beta)
            if record is None:
                return {**original,"action":actor_action(model,s,raw,board,original["action"])}
            acts=torch.tensor(record["actions"],dtype=torch.long)[None]
            x=torch.as_tensor(record["features"],dtype=torch.float32)[None]
            phi=x[:,:,:len(grounded.FEATURES)]
            value=torch.as_tensor(record["base"],dtype=torch.float32)[None]
            q=model.commands(raw["observation"],acts,phi)
            delta=model.searched(q,x,value,torch.ones_like(value,dtype=torch.bool))[0].numpy()
            baseline=SEARCH_TEMP*np.asarray(record["base"])
            i=best(modify(baseline,delta),int(baseline.argmax()))
            return {**original,"action":record["actions"][i]}
        with patch.object(data.league,"plan",rerank):return ordinary(match,view,obs)
    return choose


@torch.no_grad()
def pack(records,route,seed):
    items=[]
    for r in records:
        board=r["paths"][route]
        all_actions,lp=parent.ARCHIVED_DISTRIBUTION(data.probe.expert.policy(seed,2),batch_obs(board["raw"]))
        lookup={tuple(p):k for k,p in enumerate(all_actions.tolist())}
        idx=[lookup[tuple(a)] for a in board["actions"]]
        actor=lp.numpy()[idx]+board["phi"]@data.probe.expert.fitted(seed)
        outcomes=np.asarray([[data.ending(r,route,d,c) for c in range(r["width"])] for d in range(data.DRAWS)],np.float32)
        items.append(dict(obs=torch.from_numpy(board["raw"]["observation"]).float(),
            actions=torch.from_numpy(board["actions"]).long(),phi=torch.from_numpy(board["phi"]),
            forecast=torch.from_numpy(board["features"]),base=torch.as_tensor(board["base"],dtype=torch.float32),
            actor=torch.as_tensor(actor,dtype=torch.float32),target=torch.from_numpy(outcomes.mean(0)),
            valid=torch.ones(r["width"],dtype=torch.bool)))
    return {k:(torch.stack([r[k] for r in items]) if k=="obs" else pad_sequence([r[k] for r in items],batch_first=True)) for k in items[0]}


def predict(model,b,ix):
    q=model.commands(b["obs"][ix],b["actions"][ix],b["phi"][ix])
    delta=model.searched(q,b["forecast"][ix],b["base"][ix],b["valid"][ix])
    return q,delta


def objective(model,b,ix):
    q,delta=predict(model,b,ix)
    mask=b["valid"][ix]
    target=b["target"][ix]
    base=b["base"][ix]
    actor=b["actor"][ix]
    count=mask.sum(1)
    def centered_cost(error):
        z=error-(error*mask).sum(1,keepdim=True)/count[:,None]
        return (z.square()*mask).sum(1)/count
    def imitation(logits,goal):
        teacher=goal.masked_fill(~mask,-torch.inf).softmax(1)
        log_policy=logits.masked_fill(~mask,-torch.inf).log_softmax(1).masked_fill(~mask,0.)
        return (teacher*(teacher.clamp_min(1e-30).log()-log_policy)).sum(1)
    return (centered_cost(q-target)+1.25*centered_cost(delta-(target-base))
            +.04*imitation(actor+GAIN*q,actor+4*target)
            +.05*imitation(SEARCH_TEMP*base+GAIN*delta,SEARCH_TEMP*(.35*base+.65*target)))


@torch.no_grad()
def evaluate(model,records,b,indices):
    rows=[]
    for ix in torch.tensor(indices,dtype=torch.long).split(24):
        q,delta=predict(model,b,ix)
        for j,i in enumerate(ix.tolist()):
            r=records[i];n=r["width"]
            t=b["target"][i,:n].numpy()
            row={k:r[k] for k in ("index","sim","op","own","foe","seat","lineup","opp_lineup")}
            for label,baseline,correction in (("actor",b["actor"][i,:n].numpy(),q[j,:n].numpy()),
                ("searched",SEARCH_TEMP*b["base"][i,:n].numpy(),delta[j,:n].numpy())):
                updated=modify(baseline,correction)
                keep=int(baseline.argmax())
                pick=best(updated,keep)
                row[label]=dict(keep=keep,pick=pick,delta=float(t[pick]-t[keep]),changed=keep!=pick,
                                 kl=trust.direct_kl(baseline,updated))
                assert row[label]["kl"]<=trust.CAP+1e-6
            rows.append(row)
    return rows


def fit(records,banks,arm,seed):
    path=checkpoint(seed,arm)
    metrics=data.OUT/f"{arm}-{seed}.json"
    if path.exists() and metrics.exists():return
    torch.manual_seed(710284+seed)
    b=banks[SOURCE[arm]]
    model=JointStudent(seed,b["forecast"].shape[-1])
    final=model.encoder.pokemon_encoder.layers[-1]
    start={k:t.detach().clone() for k,t in final.named_parameters()}
    opt=torch.optim.AdamW([dict(params=final.parameters(),lr=4e-5),
        dict(params=list(model.command.parameters())+list(model.after_search.parameters()),lr=.00065)],weight_decay=.003)
    train=[i for i,r in enumerate(records) if not r["validation"]]
    held=[i for i,r in enumerate(records) if r["validation"]]
    assert (len(train),len(held))==(192,40)
    mixture=data.read(data.league.OUT/"weights.json")["weights"]
    counts={op:sum(records[i]["op"]==op for i in train) for op in mixture}
    weight=torch.tensor([mixture[r["op"]]*len(train)/counts[r["op"]] for r in records],dtype=torch.float32)
    gen=torch.Generator().manual_seed(410038+seed)
    curves=[]
    for epoch in range(EPOCHS):
        losses=[]
        for ix in torch.tensor(train)[torch.randperm(len(train),generator=gen)].split(16):
            loss=(weight[ix]*objective(model,b,ix)).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],.7,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        curves.append(float(np.mean(losses)))
    shift=float(torch.sqrt(sum((v.detach()-start[k]).square().sum() for k,v in final.named_parameters())))
    assert np.isfinite(shift) and shift>0
    validation={source:evaluate(model,records,banks[source],held) for source in data.PATHS}
    training=evaluate(model,records,b,train)
    grounded.atomic(path,dict(model=model.state_dict(),seed=seed,arm=arm,forecast_dim=b["forecast"].shape[-1]))
    data.league.v1.save(metrics,dict(seed=seed,arm=arm,curves=curves,block_l2_change=shift,validation=validation,training=training))
    print(arm,seed,"final block change",shift,"loss",curves[0],curves[-1],flush=True)


def aggregate():
    mix=data.read(data.league.OUT/"weights.json")["weights"]
    results={}
    for source in data.PATHS:
        loaded={arm:[data.read(data.OUT/f"{arm}-{s}.json")["validation"][source] for s in data.SEEDS] for arm in ARMS}
        values=[]
        for i in range(40):
            all_rows=[rr[i] for arm in ARMS for rr in loaded[arm]]
            assert len({r["sim"] for r in all_rows})==1
            v=[np.mean([arr[i]["searched"]["delta"] for arr in loaded[a]]) for a in ARMS]
            changes=[np.mean([arr[i]["searched"]["changed"] for arr in loaded[a]]) for a in ARMS]
            values.append((all_rows[0]["op"],[v[0],v[1],v[1]-v[0],*changes]))
        result=np.zeros(5);boot=np.zeros((20000,5))
        rng=np.random.default_rng(79207126)
        for op,w in mix.items():
            z=np.asarray([row for role,row in values if role==op])
            result+=w*z.mean(0)
            boot+=w*z[rng.choice(len(z),size=(len(boot),len(z)))].mean(1)
        results[source]={k:dict(estimate=float(result[j]),paired_95=np.quantile(boot[:,j],[.025,.975]).tolist())
            for j,k in enumerate((*ARMS,"difference","sampled_changed","visited_changed"))}
    data.league.v1.save(data.OUT/"validation.json",results)
    print(results,flush=True)


def smoke():
    fixture=next(r for r in data.pick_fixtures() if (data.RUN/"roots"/(str(r["spec"][0])+".pkl.gz")).exists())
    r=data.load_root(fixture["spec"][0]);board=r["paths"]["searched"]
    model=JointStudent(r["seed"],board["features"].shape[-1])
    obs=batch_obs(board["raw"])["observation"]
    acts=torch.from_numpy(board["actions"].astype(np.int64))[None]
    phi=torch.from_numpy(board["phi"])[None]
    q=model.commands(obs,acts,phi)
    base=torch.as_tensor(board["base"],dtype=torch.float32)[None]
    d=model.searched(q,torch.from_numpy(board["features"])[None],base,torch.ones_like(base,dtype=torch.bool))
    torch.testing.assert_close(d,torch.zeros_like(d))
    torch.testing.assert_close(q,torch.zeros_like(q))
    kl=trust.direct_kl(SEARCH_TEMP*base[0].numpy(),modify(SEARCH_TEMP*base[0].numpy(),np.linspace(-1,1,len(acts[0]))))
    assert kl<=trust.CAP+1e-6
    loss=(d[0]*torch.arange(len(acts[0]))).sum();loss.backward()
    print("Zero update reproduces root rankings; bounded perturbation KL",kl,flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--smoke",action="store_true")
    args=ap.parse_args()
    data.probe.init()
    if args.smoke:return smoke()
    paths=(Path(__file__),data.OUT/"data-inputs.json",data.OUT/"protocol.md",data.OUT/"data.json",
           Path(contextual.__file__),Path(trust.__file__),*[data.probe.expert.round_dir(2)/f"policy-{s}.pt" for s in data.SEEDS])
    data.league.write_locked(data.OUT/"fit-inputs.json",dict(epochs=EPOCHS,batch=16,gain=GAIN,search_temperature=SEARCH_TEMP,
        sources={str(p.relative_to(data.league.ROOT)):data.league.v1.filehash(p) for p in paths}))
    records=[data.load_root(f["spec"][0]) for f in data.pick_fixtures()]
    for seed in data.SEEDS:
        banks={s:pack(records,s,seed) for s in data.PATHS}
        for arm in ARMS:fit(records,banks,arm,seed)
    aggregate()


if __name__=="__main__":main()

