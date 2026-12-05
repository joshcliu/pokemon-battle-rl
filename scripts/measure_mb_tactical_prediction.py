"""Measure out-of-roster action-value ranking separately for short-horizon states and battle wins."""
from collections import defaultdict

import numpy as np
import torch
import train_mb_tactical_effects as trainer


def metrics(records,prediction,target,indices):
    cross=xx=yy=pair_credit=pair_count=0.
    board_count=0
    for i in indices:
        n=len(records[i]["target"])
        p=prediction[i,:n]
        y=target[i,:n]
        ok=np.isfinite(y)
        if ok.sum()<2:continue
        p=p[ok]-p[ok].mean()
        y=y[ok]-y[ok].mean()
        cross+=np.mean(p*y)
        xx+=np.mean(p*p)
        yy+=np.mean(y*y)
        a,b=np.triu_indices(len(y),1)
        true=np.sign(y[a]-y[b])
        model=np.sign(p[a]-p[b])
        valid=true!=0
        if valid.any():
            pair_credit+=float(np.mean((model[valid]==true[valid])+.5*(model[valid]==0)))
            pair_count+=1
        board_count+=1
    denom=np.sqrt(xx*yy)
    return dict(boards=board_count,within_board_correlation=float(cross/denom) if denom else None,
                ranking_on_strict_pairs=float(pair_credit/pair_count) if pair_count else None,
                boards_with_strict_pairs=int(pair_count))


@torch.no_grad()
def main():
    trainer.init()
    records,_,tensors,_,_=trainer.load_data()
    slots,joint,targets,masks,deployed,auth_mask,*_=tensors
    valid=[i for i,r in enumerate(records) if r["valid"]]
    partitions={"all_validation":valid,
        "earlier_48":[i for i in valid if records[i]["split"]=="validation48"],
        "separate_40":[i for i in valid if records[i]["split"]=="validation40"]}
    observed=targets.numpy().copy()
    observed[~masks.numpy()]=np.nan
    actual=deployed.numpy().copy()
    actual[~auth_mask.numpy()]=np.nan
    results={}
    for arm in trainer.ARMS:
        by_seed={}
        for seed in trainer.SEEDS:
            m,_=trainer.trained(seed,arm)
            out=torch.cat([m(slots[ix],joint[ix]) for ix in torch.arange(len(slots)).split(128)]).numpy()
            qs={"cheap_terminal":(out[:,:,0],observed[:,:,0]),"deployed_terminal":(out[:,:,0]+out[:,:,1],actual)}
            if arm=="tacticaleffects":
                qs.update(first_margin=(out[:,:,2],observed[:,:,1]),third_margin=(out[:,:,3],observed[:,:,2]))
            by_seed[seed]={p:{k:metrics(records,x,y,ids) for k,(x,y) in qs.items()} for p,ids in partitions.items()}
        pooled={}
        for panel in partitions:
            pooled[panel]={}
            for outcome in by_seed[trainer.SEEDS[0]][panel]:
                sample=[by_seed[s][panel][outcome] for s in trainer.SEEDS]
                vals={k:float(np.mean([x[k] for x in sample])) for k in ("within_board_correlation","ranking_on_strict_pairs") if all(x[k] is not None for x in sample)}
                pooled[panel][outcome]={**vals,"boards":sample[0]["boards"],"boards_with_strict_pairs":sample[0]["boards_with_strict_pairs"]}
        results[arm]=dict(mean_across_models=pooled,by_seed=by_seed)
    trainer.data.league.v1.save(trainer.data.OUT/"prediction.json",results)
    for arm,r in results.items():print(arm,r["mean_across_models"]["all_validation"],flush=True)


if __name__=="__main__":main()

