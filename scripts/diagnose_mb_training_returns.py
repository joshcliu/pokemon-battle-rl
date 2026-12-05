"""Measure reproducible within-position value differences on the reserved training-validation rosters."""
import gzip
import pickle
import numpy as np
import torch

import mb_grounded_joint as grounded
import mb_training_returns as data

@torch.no_grad()
def main():
    data.init()
    groups={}
    per_fixture=[]
    for i in range(data.GAMES):
        with gzip.open(data.path(i),"rb") as f:g=pickle.load(f)
        if not g["validation"]:continue
        seed=g["seed"]
        model=grounded.trained(seed,0)
        entries=[]
        for row in g["rows"]:
            out=(row["outcomes"][:,:,0]+1)/2
            mask=np.isfinite(out).all(0)
            if mask.sum()<2:continue
            outcomes=out[:,mask]
            phi=row["mechanics"][mask]
            prior=row["logp"][mask]+phi@grounded.ei.fitted(seed)
            base=int(prior.argmax())
            q=model.scorer(torch.as_tensor(row["obs"])[None],torch.as_tensor(row["actions"][mask]).long()[None],
                  torch.as_tensor(phi)[None],model.backbone.base.pi_features_extractor)[0].numpy()
            predicted=int((prior+grounded.GAIN*q).argmax())
            holdouts=[]
            for j in range(len(outcomes)):
                seen=np.delete(outcomes,j,axis=0).mean(0)
                options=np.flatnonzero(seen==seen.max())
                chosen=int(options[prior[options].argmax()])
                holdouts.append(float(outcomes[j,chosen]-outcomes[j,base]))
            entries.append([np.mean(holdouts),float((outcomes[:,predicted]-outcomes[:,base]).mean()),
                            float(outcomes[:,base].mean()),int(predicted!=base)])
        if entries:
            per_fixture.append(dict(sim=g["sim"],own=g["own"],foe=g["foe"],seed=seed,roots=len(entries),
                                    sums=np.sum(entries,axis=0).tolist()))
    sums=np.array([x["sums"] for x in per_fixture]);counts=np.array([x["roots"] for x in per_fixture])
    estimate=sums.sum(0)/counts.sum()
    rng=np.random.default_rng(225406)
    boot=rng.multinomial(len(counts),np.full(len(counts),1/len(counts)),size=10000)
    ci=np.quantile((boot@sums)/(boot@counts)[:,None],[.025,.975],axis=0)
    keys=("simulator_splits_vs_parent","warmstart_vs_parent","parent_score","warmstart_change_rate")
    for j,key in enumerate(keys):
        groups[key]=dict(estimate=float(estimate[j]),fixture_bootstrap_95=ci[:,j].tolist())
    result=dict(positions=int(counts.sum()),fixtures=len(per_fixture),metrics=groups,per_fixture=per_fixture,
                note="Draw-level cross-validation within a single training simulator world. Zero shared rosters with the fit split. Warm-start epoch selected on these validation rosters. No full-game league results included.")
    data.league.v1.save(data.OUT/"branch-validation.json",result)
    print(result["positions"],result["fixtures"],groups,flush=True)

if __name__=="__main__":main()

