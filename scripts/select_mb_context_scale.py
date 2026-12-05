"""Choose how much to trust the joint values on unseen training rosters and check out-of-fold gain."""
import numpy as np
import torch
import mb_contextual_credit as trained

SCALES=(0.,4.,8.,16.,32.,64.,128.)
@torch.no_grad()
def main():
    trained.init();d=trained.dataset()
    ix=d["val"].nonzero().flatten()
    games=d["game"][ix].numpy();rows=[]
    for seed in trained.parent.SEEDS:
        keep=ix[d["seed"][ix]==seed]
        net,ex=trained.trained(seed)
        for positions in keep.split(128):
            raw=d["obs"][positions];phi=d["phi"][positions]
            q=net(trained.contextual(ex,raw),raw,d["actions"][positions],phi,ex).numpy()
            target=d["target"][positions].numpy()
            base=d["parent"][positions].numpy()+phi.numpy()@trained.ei.fitted(seed)
            for j,n in enumerate(positions.tolist()):
                picks=[int((base[j]+s*q[j]).argmax()) for s in SCALES]
                rows.append(dict(game=int(d["game"][n]),seed=seed,picks=picks,returns=target[j,picks].tolist(),
                                 q=q[j].tolist(),observed=target[j].tolist()))
    events=np.array([r["returns"] for r in rows]);g=np.array([r["game"] for r in rows])
    ids=np.unique(g);ids=np.random.default_rng(81293).permutation(ids)
    folds={int(k):i%4 for i,k in enumerate(ids)};fold=np.array([folds[int(k)] for k in g])
    held=np.empty(len(g));choices=[]
    for f in range(4):
        means=events[fold!=f].mean(0)
        chosen=int(np.argmax(means));choices.append(SCALES[chosen])
        held[fold==f]=events[fold==f,chosen]-events[fold==f,0]
    total=np.array([held[g==i].sum() for i in ids]);counts=np.array([(g==i).sum() for i in ids])
    boot=np.random.default_rng(92791).multinomial(len(ids),np.full(len(ids),1/len(ids)),size=10000)
    ci=np.quantile((boot@total)/(boot@counts),[.025,.975]).tolist()
    gains=(events-events[:,:1]).mean(0);idx=int(np.argmax(gains))
    result=dict(roots=len(g),fixtures=len(ids),scales=SCALES,mean_gain_vs_parent=gains.tolist(),
       fold_scales=choices,heldout_tuning_gain=float(held.mean()),fixture_95=ci,selected_scale=SCALES[idx],
       caveat="Epoch selection also used these training-validation rosters. This is a scaling diagnostic; the five-opponent league is independent.")
    trained.league.write_locked(trained.data.OUT/"scale-diagnostic.json",result)
    print(result,flush=True)
if __name__=="__main__":main()

