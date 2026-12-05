"""Learn an opponent-response correction to the public joint-command prior on training outcomes."""
import functools
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import mb_contextual_credit as base
import mb_reply_credit as replies

@functools.lru_cache(maxsize=1)
def tables():
    from vgc_bench.src.utils import moves,glob_obs_len,side_obs_len
    from poke_env.data import GenData
    metadata=GenData.from_gen(9).moves
    return glob_obs_len+side_obs_len+2,torch.tensor([[name in replies.data.PROTECT,
        metadata.get(name,{}).get("category") in ("Physical","Special"),
        metadata.get(name,{}).get("target") in ("allAdjacent","allAdjacentFoes","all")] for name in moves])

def features(obs,pairs,phi,p):
    start,table=tables();raw=obs.reshape(len(obs),12,-1)
    active=raw[:,:6,-9:-7].transpose(1,2)
    moveids=(active@raw[:,:6,start:start+4]).long()
    press=p[:,:,3:5]+p[:,:,[5]]
    hit_own=1-(1-press).prod(1)
    protect=p[:,:,2];switch=p[:,:,1];aggression=p[:,:,3:6].sum(-1)
    own_protect=[];own_switch=[];targeted=[];status=[]
    for j in (0,1):
        a=pairs[:,:,j].long()
        ismove=a>=7;t=(a-7)%5
        ids=moveids[:,j].gather(1,((a-7).clamp_min(0)%20)//5)
        properties=table[ids]
        damage=properties[:,:,1]&ismove
        spread=properties[:,:,2]&damage
        target=torch.stack([t==3,t==4],dim=-1)
        targeted.append(((damage[:,:,None]&target)|spread[:,:,None]).float())
        status.append(((ismove&~damage)[:,:,None]&target).float())
        own_protect.append((ismove&properties[:,:,0]).float());own_switch.append(((a>0)&(a<7)).float())
    hits=targeted[0]+targeted[1];support=status[0]+status[1]
    guard=torch.stack(own_protect,dim=-1);leave=torch.stack(own_switch,dim=-1)
    both=targeted[0]*targeted[1]
    def dot(action,prob):return (action*prob[:,None,:]).sum(-1)
    guarded=dot(hits,protect); resisted=dot(hits,switch)
    return torch.stack([guarded,resisted,guarded*phi[:,:,0],resisted*phi[:,:,0],
        dot(both,protect),dot(both,switch),dot(hits,aggression)*phi[:,:,1],
        dot(support,protect),dot(support,switch),dot(guard,hit_own),dot(leave,hit_own),
        dot(guard,hit_own)*phi[:,:,6],dot(leave,hit_own)*phi[:,:,8],
        dot(targeted[0],press[:,:,1])*guard[:,:,1]+dot(targeted[1],press[:,:,0])*guard[:,:,0],
        dot(targeted[0],press[:,:,0])+dot(targeted[1],press[:,:,1])],dim=-1)

def weights(seed):return replies.data.OUT/f"joint-response-{seed}.json"

@torch.no_grad()
def fit(seed,d):
    q,ex=base.trained(seed);op=replies.trained(seed)
    design=[];prediction=[]
    for i in torch.arange(len(d["obs"])).split(96):
        raw=d["obs"][i];pairs=d["actions"][i];phi=d["phi"][i]
        t=base.contextual(ex,raw)
        p=op(t,raw).softmax(-1)
        design.append(features(raw,pairs,phi,p))
        prediction.append(q(t,raw,pairs,phi,ex))
    x=torch.cat(design).numpy();qpred=torch.cat(prediction).numpy();y=d["target"].numpy()
    x=x-x.mean(1,keepdims=True);res=(y-qpred);res-=res.mean(1,keepdims=True)
    games=d["game"].numpy();tr=~d["val"].numpy();va=~tr
    assert not set(games[tr])&set(games[va])
    scales=(.1,1.,10.,100.)
    def ridge(mask,penalty):
        xv=x[mask].reshape(-1,x.shape[-1]).astype(float);yv=res[mask].ravel().astype(float)
        return np.linalg.solve(xv.T@xv+penalty*np.eye(xv.shape[-1]),xv.T@yv)
    ids=np.unique(games[tr]);ids=np.random.default_rng(76983+seed).permutation(ids)
    fold=np.isin(games,ids[::5]);u=tr&fold
    losses=[np.mean((x[u]@ridge(tr&~fold,a)-res[u])**2) for a in scales]
    a=scales[int(np.argmin(losses))];w=ridge(tr,a)
    baseline=d["parent"].numpy()+np.einsum("bcd,bd->bc",d["phi"].numpy(),np.stack([base.ei.fitted(int(s)) for s in d["seed"]]))
    before=baseline+base.BETA*qpred;after=before+base.BETA*(x@w)
    i=np.arange(len(y));diff=y[i,after.argmax(1)]-y[i,before.argmax(1)]
    output=dict(seed=seed,penalty=a,weights=w.tolist(),fit=int(tr.sum()),heldback=int(va.sum()),
         base_mse=float((res[va]**2).mean()),corrected_mse=float(((x[va]@w-res[va])**2).mean()),
         branch_gain_vs_context=float(diff[va].mean()),changed=int((after[va].argmax(1)!=before[va].argmax(1)).sum()))
    replies.data.league.write_locked(weights(seed),output)
    print(seed,{k:v for k,v in output.items() if k!="weights"},flush=True)

@functools.lru_cache(maxsize=4)
def coef(seed):
    file=json.loads(weights(seed).read_text());assert file["seed"]==seed
    return torch.tensor(file["weights"],dtype=torch.float32)

def policy(seed,own,foe,mode):
    q,ex=base.trained(seed);op=replies.trained(seed);w=coef(seed)
    choose=base.ORIGINAL(mode,seed,own,foe,"candidate")
    def act(match,view,obs):
        def distribution(backbone,raw):
            pairs,lp=base.parent.ARCHIVED_DISTRIBUTION(backbone,raw)
            phi=torch.from_numpy(base.ei.mechanics(view,pairs).astype(np.float32))[None]
            tokens=base.contextual(ex,raw["observation"]);pr=op(tokens,raw["observation"]).softmax(-1)
            x=features(raw["observation"],pairs[None],phi,pr)
            value=q(tokens,raw["observation"],pairs[None],phi,ex)+x@w
            return pairs,(lp+base.BETA*value[0]).log_softmax(0)
        with patch.object(base.ei,"distribution",distribution):return choose(match,view,obs)
    return act

if __name__=="__main__":
    base.init();torch.set_num_threads(2)
    replies.data.league.write_locked(replies.data.OUT/"joint-inputs.json",dict(source=replies.data.league.v1.filehash(Path(__file__)),
                 context={s:base.league.v1.filehash(base.checkpoint(s)) for s in base.parent.SEEDS},
                 replies={s:base.league.v1.filehash(replies.checkpoint(s)) for s in base.parent.SEEDS}))
    d=base.dataset()
    for s in base.parent.SEEDS:fit(s,d)

