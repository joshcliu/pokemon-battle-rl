"""Combine frozen transformer policies with an equal or terminal-return-trained public router."""
import functools
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import mb_benchmark_league as league
import mb_command_coverage as coverage
import mb_expert_iteration as expert
import mb_paired_improvement_bank as original
from mb_pair_policy import ARCHIVED_DISTRIBUTION, SEEDS
from train_mb_pair_ppo import init

NAME="sketch5-mb-policy-ensemble"
RUN=league.ROOT/"runs"/NAME
OUT=league.ROOT/"results"/NAME
ARMS=("pooledprior","routedprior")
ORIGINAL=league.battle_policy


def checkpoint(seed,arm):
    if arm=="pooledprior":return OUT/"ensemble.json"
    return RUN/"models"/f"router-{seed}.pt"


@torch.no_grad()
def members(raw):
    distributions=[ARCHIVED_DISTRIBUTION(expert.policy(s,2),raw) for s in SEEDS]
    pairs=distributions[0][0]
    assert all(torch.equal(pairs,p) for p,_ in distributions)
    return pairs,torch.stack([lp for _,lp in distributions])


def features(logp,phi):
    prob=logp.exp()
    shared=prob.mean(0)
    entropy=-(prob*logp).sum(1)
    divergence=(prob*(logp-shared.clamp_min(1e-30).log())).sum(1)
    expected=prob@phi
    return torch.cat([entropy/5,divergence,(expected-expected.mean(0)).flatten(),expected.mean(0)])


class Router(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(dim,32),nn.Tanh(),nn.Linear(32,4))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self,x):return .90*self.net(x).softmax(-1)+.025


@functools.lru_cache(maxsize=4)
def router(seed):
    ck=torch.load(checkpoint(seed,"routedprior"),map_location="cpu",weights_only=True)
    m=Router(ck["dim"]);m.load_state_dict(ck["model"])
    return m.requires_grad_(False).eval()


def policy(seed,own,foe,mode,arm):
    original=ORIGINAL(mode,seed,own,foe,"candidate")
    def act(match,view,obs):
        def distribution(_,raw):
            p,lp=members(raw)
            if arm=="pooledprior":w=lp.new_full((4,),.25)
            else:w=router(seed)(features(lp,torch.tensor(expert.mechanics(view,p),dtype=lp.dtype)))
            return p,(lp+w.log()[:,None]).logsumexp(0)
        with patch.object(expert,"distribution",distribution):return original(match,view,obs)
    return act


def raw_rows():
    import gzip,pickle
    for i,j in json.loads((original.OUT/"inputs.json").read_text())["cases"]:
        with gzip.open(original.frame_path(i,j),"rb") as stream:yield pickle.load(stream)
    spec=json.loads((coverage.OUT/"inputs.json").read_text())
    for case in spec["large"]+spec["validation"]:yield coverage.read(case)


def main():
    init()
    refs={str((expert.round_dir(2)/f"policy-{s}.pt").relative_to(league.ROOT)):league.v1.filehash(expert.round_dir(2)/f"policy-{s}.pt") for s in SEEDS}
    league.write_locked(OUT/"ensemble.json",dict(members=refs,prior="arithmetic mean of legal-order probabilities",protocol=league.v1.filehash(OUT/"protocol.md")))
    league.write_locked(OUT/"inputs.json",dict(source=league.v1.filehash(Path(__file__)),ensemble=league.v1.filehash(OUT/"ensemble.json"),
                        data={study.NAME:league.v1.filehash(study.OUT/"data.json") for study in (original,coverage)}))
    fit=[];valid=[];matrix=[]
    from vgc_posttrain import batch_obs
    for row in raw_rows():
        pairs,lp=members(batch_obs(row["raw"]))
        np.testing.assert_array_equal(pairs.numpy(),row["pairs"])
        phi=torch.as_tensor(row["phi"],dtype=lp.dtype)
        selected=torch.tensor(row["chosen"])
        sample=(features(lp,phi),lp[:,selected],phi[selected],torch.as_tensor(row["deployed"]),row["op"])
        (valid if row["validation"] else fit).append(sample)
        matrix.append({k:row[k] for k in ("own","foe","op","sim","seed","validation")})
    assert {r["sim"] for r in matrix if r["validation"]}.isdisjoint(r["sim"] for r in matrix if not r["validation"])
    train_rosters={r[k] for r in matrix if not r["validation"] for k in ("own","foe")}
    assert train_rosters.isdisjoint(r[k] for r in matrix if r["validation"] for k in ("own","foe"))
    mix=json.loads((league.OUT/"weights.json").read_text())["weights"]
    def pack(rows):
        x,lp,phi,y,ops=zip(*rows,strict=True)
        w=torch.tensor([mix[o]*len(ops)/ops.count(o) for o in ops],dtype=torch.float32)
        return torch.stack(x),torch.stack(lp),torch.stack(phi),torch.stack(y),w
    training=pack(fit);validation=pack(valid)
    def calc(m,batch,seed,ix):
        x,lp,phi,y,w=batch
        rw=m(x[ix]);combined=(lp[ix]+rw.log()[:,:,None]).logsumexp(1)
        bias=phi[ix]@torch.tensor(expert.fitted(seed),dtype=lp.dtype)
        baseline=lp[ix].logsumexp(1)+bias
        p=(combined+bias).softmax(1);q=baseline.softmax(1)
        gain=((p-q)*y[ix]).sum(1)
        diff=y[ix].gather(1,p.argmax(1,keepdim=True))-y[ix].gather(1,q.argmax(1,keepdim=True))
        penalty=(rw*(rw.log()+np.log(4.))).sum(1)
        return (w[ix]*(-gain+.014*penalty)).mean(),dict(expected=float((w[ix]*gain.detach()).mean()),greedy=float((w[ix]*diff.flatten()).mean()),
            changed=int((q.argmax(1)!=p.argmax(1)).sum()))
    summary={}
    from mb_grounded_joint import atomic
    for seed in SEEDS:
        torch.manual_seed(270130+seed);rng=torch.Generator().manual_seed(89431+seed)
        m=Router(training[0].shape[1]);opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.004)
        ids=torch.randint(len(fit),(len(fit),),generator=rng)
        for _ in range(24):
            for ix in ids[torch.randperm(len(ids),generator=rng)].split(48):
                loss,_=calc(m,training,seed,ix);opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),.5,error_if_nonfinite=True);opt.step()
        with torch.no_grad():
            summary[seed]={k:calc(m,b,seed,torch.arange(len(b[0])))[1] for k,b in (("fit",training),("heldout",validation))}
        atomic(checkpoint(seed,"routedprior"),dict(seed=seed,dim=training[0].shape[1],model=m.state_dict()))
    league.v1.save(OUT/"training.json",dict(fit=len(fit),validation=len(valid),fit_rosters=len(train_rosters),metrics=summary,fixtures=matrix))
    print(summary,flush=True)


if __name__=="__main__":main()

