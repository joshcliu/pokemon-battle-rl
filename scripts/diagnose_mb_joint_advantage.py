"""Test whether the branch critic predicts advantages of actions actually sampled by PPO."""
import gzip
import pickle
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

import mb_grounded_joint as grounded
import mb_training_returns as data
import train_mb_grounded_joint as training
import train_mb_pair_ppo as ppo

@torch.no_grad()
def collect(seed):
    model=grounded.trained(seed,0)
    records=[]
    for k in range(ppo.SHARDS):
        with gzip.open(training.path(seed,"grounded",0,k),"rb") as f:r=pickle.load(f)
        frames=[ppo.decode(x) for x in r["frames"]]
        dist,_,ids=grounded.probabilities(model,frames)
        actions=torch.tensor(r["actions"])
        torch.testing.assert_close(dist.log_prob(actions),torch.tensor(r["old"]),atol=3e-4,rtol=1e-4)
        obs=torch.from_numpy(np.stack([f[0]["observation"] for f in frames])).float()
        phi=pad_sequence([torch.from_numpy(f[3]) for f in frames],batch_first=True)
        q=model.scorer(obs,ids,phi,model.backbone.base.pi_features_extractor)
        control=q.gather(1,actions[:,None]).flatten()-(dist.probs*q).sum(1)
        records.extend((k,seed,op,float(c),float(a)) for c,a,op in zip(control,r["adv"],[r["opponent"]]*len(actions),strict=True))
    return records

def summarize(rows):
    x=np.array([[k,s,c,a] for k,s,_,c,a in rows])
    fold=(x[:,0]+x[:,1]).astype(int)%2
    adj=x[:,3].copy()
    coefficients=[]
    for group in (0,1):
        train=x[fold!=group]
        cov=np.cov(train[:,2],train[:,3])
        coeff=float(np.clip(cov[0,1]/max(cov[0,0],1e-10),0.,1.))
        coefficients.append(coeff)
        adj[fold==group]-=coeff*x[fold==group,2]
    return dict(decisions=len(x),pearson=float(np.corrcoef(x[:,2],x[:,3])[0,1]),
                coefficients=coefficients,advantage_variance_reduction=1-float(np.var(adj)/np.var(x[:,3])))
    
if __name__=="__main__":
    ppo.init()
    rows=[r for s in grounded.parent.SEEDS for r in collect(s)]
    result=dict(all=summarize(rows),by_opponent={op:summarize([r for r in rows if r[2]==op]) for op in grounded.league.OPPONENTS},
                by_seed={s:summarize([r for r in rows if r[1]==s]) for s in grounded.parent.SEEDS},
                note="On-policy update-zero decisions only. Estimate clipped coefficients on alternate shards and apply out of fold. This measures variance of sampled GAE advantages, not variance of parameter gradients.")
    data.league.v1.save(data.OUT/"control-variate.json",result)
    print(result["all"],flush=True)

