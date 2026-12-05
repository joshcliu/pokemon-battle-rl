"""Estimate joint command values and measure tactical transfer on roster-disjoint fixtures."""
import argparse
import functools
import gzip
import json
import pickle
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import mb_benchmark_league as league
import mb_expert_iteration as expert
import mb_policy_ensemble as ensemble
import mb_tactical_data as data
import mb_tactical_features as semantic
from mb_grounded_joint import atomic
from mb_pair_policy import ARCHIVED_DISTRIBUTION, SEEDS
from train_mb_pair_ppo import init
from vgc_posttrain import batch_obs

ARMS=("tacticalterminal","tacticaleffects")
SCALES=(4,12,28,52)
EPOCHS=16
BATCHES=48
ORIGINAL=league.battle_policy


class ActionValues(nn.Module):
    def __init__(self,slot_dim,joint_dim):
        super().__init__()
        self.slot=nn.Sequential(nn.Linear(slot_dim,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
        self.joint=nn.Sequential(nn.Linear(96+joint_dim,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,4))

    def forward(self,slots,joints):
        left,right=self.slot(slots).unbind(-2)
        return self.joint(torch.cat((left+right,left*right,joints),-1))


def checkpoint(seed,arm):
    return data.RUN/"models"/f"{arm}-{seed}.pt"


@functools.lru_cache(maxsize=8)
def trained(seed,arm):
    ck=torch.load(checkpoint(seed,arm),map_location="cpu",weights_only=True)
    model=ActionValues(*ck["dimensions"])
    model.load_state_dict(ck["model"])
    scale=json.loads((data.OUT/"selection.json").read_text())[arm]["scale"]
    return model.requires_grad_(False).eval(),scale


def correction(out):
    # Compare exactly the same action-local correction on four sampled and all legal orders.
    return (out[...,0]+out[...,1]).clamp(-.5,.5)


def policy(seed,own,foe,mode,arm):
    original=ORIGINAL(mode,seed,own,foe,"candidate")
    model,scale=trained(seed,arm)
    def act(match,view,obs):
        @torch.no_grad()
        def distribution(transformer,raw):
            pairs,base=ARCHIVED_DISTRIBUTION(transformer,raw)
            if len(pairs)<2:return pairs,base
            phi=expert.mechanics(view,pairs)
            slots,joint=semantic.features(view,pairs.numpy(),phi)
            out=model(torch.from_numpy(slots),torch.from_numpy(joint))
            return pairs,(base+scale*correction(out)).log_softmax(0)
        with patch.object(expert,"distribution",distribution):return original(match,view,obs)
    return act


def means(draws):
    count=np.isfinite(draws).sum(0)
    return np.divide(np.nansum(draws,axis=0),count,out=np.full(count.shape,np.nan,np.float32),where=count>0)


def load_data():
    groups=defaultdict(list)
    records=[]
    max_actions=0
    roster_sets=[set(),set()]
    for f in json.loads((data.OUT/"data.json").read_text())["fixtures"]:
        with gzip.open(data.path(f["source"],f["index"]),"rb") as stream:
            g=pickle.load(stream)
        valid=g["validation"]
        roster_sets[int(valid)].update((g["own"],g["foe"]))
        for r in g["rows"]:
            draws=r["observed"]
            extra=r["refined"]
            if extra is not None:draws=np.concatenate((draws,extra),0)
            targets=means(draws)
            targets[:,0]=(targets[:,0]+1)/2
            if np.isfinite(targets).all(1).sum()<2:continue
            assert np.isfinite(r["slot"]).all() and np.isfinite(r["joint"]).all()
            record=dict(slot=r["slot"],joint=r["joint"],target=targets,sim=g["sim"],seed=g["seed"],op=g["op"],
                        group=(f["source"],f["index"]),valid=valid,split=r["split"],logp=r["logp"])
            if r["deployed"] is not None:
                assert valid==(r["split"]!="fit") and np.isfinite(r["deployed"]).all()
                record["auth"]=r["deployed"].mean(0)
            if extra is not None:
                ok=np.isfinite(extra[:,:,0]).all(1)
                if ok.any():
                    record["independent"]=(extra[ok,:,0].mean(0)+1)/2
                    y=r["observed"][:,:,0]
                    record["original"]=(y[np.isfinite(y).all(1)].mean(0)+1)/2
            groups[record["group"]].append(len(records))
            records.append(record)
            max_actions=max(max_actions,len(targets))
    assert roster_sets[0].isdisjoint(roster_sets[1])
    length=len(records)
    dims=records[0]["slot"].shape[-1],records[0]["joint"].shape[-1]
    slot=np.zeros((length,max_actions,2,dims[0]),np.float32)
    joint=np.zeros((length,max_actions,dims[1]),np.float32)
    target=np.full((length,max_actions,3),np.nan,np.float32)
    deployed=np.full((length,max_actions),np.nan,np.float32)
    independent=np.full((length,4),np.nan,np.float32)
    for i,row in enumerate(records):
        n=len(row["target"])
        slot[i,:n],joint[i,:n],target[i,:n]=row["slot"],row["joint"],row["target"]
        if "auth" in row:deployed[i,:n]=row["auth"]
        if "independent" in row:independent[i]=row["independent"]
    masks=np.isfinite(target).all(-1)
    auth_mask=np.isfinite(deployed)
    tensors=tuple(torch.as_tensor(x) for x in (slot,joint,np.nan_to_num(target),masks,
                  np.nan_to_num(deployed),auth_mask,np.nan_to_num(independent),np.isfinite(independent).all(1)))
    return records,groups,tensors,dims,[len(x) for x in roster_sets]


def center(value,mask):
    return (value-(value*mask).sum(1,keepdim=True)/mask.sum(1,keepdim=True).clamp_min(1))*mask


def regression(estimated,target,mask):
    dif=center(estimated-target,mask)
    per_board=dif.square().sum(1)/mask.sum(1).clamp_min(1)
    return per_board.sum()/(mask.sum(1)>1).sum().clamp_min(1)


def contrast(q):
    return q[:,0]-q[:,1]-q[:,2]+q[:,3]


def update_loss(model,batch,arm):
    slots,joint,targets,mask,deployed,auth_mask,independent,refined=batch
    prediction=model(slots,joint)
    cheap,residual,m1,m3=prediction.unbind(-1)
    loss=regression(cheap,targets[:,:,0],mask)+regression(cheap+residual,deployed,auth_mask)
    loss=loss+.03*regression(residual,torch.zeros_like(residual),mask)
    if arm=="tacticaleffects":
        dense=regression(m1,targets[:,:,1],mask)+regression(m3,targets[:,:,2],mask)
        pair=(contrast(cheap)-contrast(independent)).square()
        loss=loss+.4*dense+.35*(pair*refined).sum()/refined.sum().clamp_min(1)
    return loss


def batches(records,groups,seed):
    rng=np.random.default_rng(727120+seed)
    keys=[k for k,rr in groups.items() if not records[rr[0]]["valid"]]
    sampled=rng.integers(len(keys),size=len(keys))
    all_rows=np.asarray([i for k in sampled for i in groups[keys[k]]])
    auth=[i for i in all_rows if "auth" in records[i]]
    refined=[i for i in all_rows if "independent" in records[i]]
    for _ in range(EPOCHS):
        yield [torch.from_numpy(np.concatenate([rng.choice(all_rows,32),rng.choice(auth,16),rng.choice(refined,8)])) for _ in range(BATCHES)]


@torch.no_grad()
def validation_priors(records):
    index={r["sim"]:i for i,r in enumerate(records) if r["valid"] and "auth" in r}
    assert len(index)==88
    result={s:{} for s in SEEDS}
    for row in ensemble.raw_rows():
        if not row["validation"]:continue
        i=index[row["sim"]]
        chosen=row["chosen"]
        np.testing.assert_allclose(records[i]["auth"],row["deployed"])
        for seed in SEEDS:
            pairs,lp=ARCHIVED_DISTRIBUTION(expert.policy(seed,2),batch_obs(row["raw"]))
            np.testing.assert_array_equal(row["pairs"],pairs.numpy())
            result[seed][i]=lp.numpy()[chosen]+row["phi"][chosen]@expert.fitted(seed)
    assert all(len(x)==88 for x in result.values())
    return result


def signs(q):
    a,b,c,d=q
    return ((np.sign(a-b),np.sign(c-d)),(np.sign(a-c),np.sign(b-d)))


def diagnostics(records,prior,values,scale,split):
    diffs=defaultdict(list)
    changed=0
    matrix=[]
    for i,base in prior.items():
        r=records[i]
        if r["split"]!=split:continue
        before=int(base.argmax())
        after=int((base+scale*values[i,:4]).argmax())
        changed+=int(before!=after)
        delta=float(r["auth"][after]-r["auth"][before])
        diffs[r["op"]].append(delta)
        matrix.append([r["sim"],r["op"],before,after,delta])
    weights=json.loads((league.OUT/"weights.json").read_text())["weights"]
    assert set(weights)==set(diffs)
    gain=sum(weights[k]*np.mean(v) for k,v in diffs.items())
    return dict(boards=len(matrix),changed=changed,weighted_gain=float(gain),rows=matrix)


def crossovers(records,values,scale,seed):
    count=defaultdict(int)
    for i,r in enumerate(records):
        if not r["valid"] or "independent" not in r or r["seed"]!=seed:continue
        base=r["logp"]+r["joint"][:,:16]@expert.fitted(seed)
        proposed=base+scale*values[i,:4]
        old,new,parent,learner=map(signs,(r["original"],r["independent"],base,proposed))
        count["eligible_boards"]+=1
        for o,n,p,l in zip(old,new,parent,learner,strict=True):
            if o!=n or n[0]*n[1]>=0:continue
            count["replicated_slot_reversals"]+=1
            count["parent_got_both"]+=int(p==n)
            count["learner_got_both"]+=int(l==n)
    return dict(count)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--smoke",action="store_true")
    args=ap.parse_args()
    init()
    if args.smoke:
        torch.manual_seed(0)
        slot=torch.randn(2,5,2,41)
        joint=torch.randn(2,5,38)
        mask=torch.tensor([[1,1,1,1,0],[1,1,1,1,1]],dtype=torch.bool)
        model=ActionValues(41,38)
        torch.testing.assert_close(model(slot,joint),model(slot.flip(-2),joint))
        batch=(slot,joint,torch.randn(2,5,3),mask,torch.randn(2,5),mask,torch.randn(2,4),mask[:,0])
        for arm in ARMS:
            model.zero_grad()
            loss=update_loss(model,batch,arm)
            loss.backward()
            assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters())
        print("shared slot exchange and both objectives passed",flush=True)
        return
    input_files=[Path(__file__),Path(data.__file__),Path(semantic.__file__),data.OUT/"inputs-v3.json",
                 data.OUT/"data.json",data.OUT/"protocol.md",*(expert.round_dir(2)/f"policy-{s}.pt" for s in SEEDS)]
    league.write_locked(data.OUT/"fit-inputs.json",dict(epochs=EPOCHS,batches=BATCHES,scales=SCALES,arms=ARMS,
        minibatch=["32 ordinary","16 high fidelity","8 independent crossover"],seeds=list(SEEDS),
        hashes={str(p.relative_to(league.ROOT)):league.v1.filehash(p) for p in input_files}))
    records,groups,tensors,dims,roster_counts=load_data()
    train=sum(not r["valid"] for r in records)
    priors=validation_priors(records)
    selection={};metrics={}
    for arm in ARMS:
        values={}
        learning={}
        for seed in SEEDS:
            torch.manual_seed(271992+seed)
            model=ActionValues(*dims)
            opt=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.002)
            learning[seed]=[]
            for epoch,indices in enumerate(batches(records,groups,seed)):
                losses=[]
                for ix in indices:
                    batch=tuple(v[ix] for v in tensors)
                    loss=update_loss(model,batch,arm)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                    losses.append(loss.item())
                learning[seed].append(float(np.mean(losses)))
            with torch.no_grad():
                values[seed]=torch.cat([correction(model(tensors[0][ix],tensors[1][ix])) for ix in torch.arange(len(records)).split(128)]).numpy()
            atomic(checkpoint(seed,arm),dict(dimensions=dims,model=model.state_dict(),seed=seed))
            print(arm,seed,learning[seed][0],learning[seed][-1],flush=True)
        tune={k:[diagnostics(records,priors[s],values[s],k,"validation48") for s in SEEDS] for k in SCALES}
        scale=max(SCALES,key=lambda k:np.mean([v["weighted_gain"] for v in tune[k]]))
        holdout=[diagnostics(records,priors[s],values[s],scale,"validation40") for s in SEEDS]
        selection[arm]=dict(scale=scale,tuning_gains={k:float(np.mean([v["weighted_gain"] for v in x])) for k,x in tune.items()})
        metrics[arm]=dict(tuning=tune[scale],heldout=holdout,curves=learning,
                          crossovers=[crossovers(records,values[s],scale,s) for s in SEEDS])
    league.write_locked(data.OUT/"selection.json",selection)
    league.v1.save(data.OUT/"fit.json",dict(metrics=metrics,training=train,validation=len(records)-train,
                    fit_validation_rosters=roster_counts,dimensions=dims,selection=selection))
    print(selection,flush=True)


if __name__=="__main__":main()

