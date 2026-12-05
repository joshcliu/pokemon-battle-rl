"""Measure how much learned rankings move on fit and roster-held-out four-command decisions."""
import json
import numpy as np
import torch
import train_mb_paired_improvement as fit


@torch.no_grad()
def main():
    fit.init()
    if not (fit.bank.OUT/"data.json").is_file():return
    rows=fit.dataset()
    inds=torch.tensor(np.stack([r["chosen"] for r in rows]))
    returns=torch.tensor(np.stack([r["deployed"] for r in rows]))
    weights=json.loads((fit.bank.league.OUT/"weights.json").read_text())["weights"]
    paired=[]
    for i,j in json.loads((fit.bank.OUT/"inputs.json").read_text())["cases"]:
        row=json.loads((fit.bank.RUN/"branches"/f"{i}-{j}.json").read_text())
        cheap=np.array(row["cheap"])[:4];real=np.array(row["deployed"])
        assert cheap.shape==real.shape==(4,4)
        comparisons=[]
        for choose,hold in ((slice(0,2),slice(2,4)),(slice(2,4),slice(0,2))):
            y=real[hold].mean(0)
            c=cheap[choose].sum(0).argmax();r=real[choose].sum(0).argmax()
            comparisons.append([y[c]-y[0],y[r]-y[0],y[r]-y[c]])
        paired.append(np.mean(comparisons,axis=0))
    paired=np.stack(paired)
    teacher={}
    for valid,key in ((False,"fit"),(True,"heldout")):
        ids={op:[i for i,r in enumerate(rows) if r["op"]==op and r["validation"]==valid] for op in weights}
        mix=sum(weights[k]*paired[v].mean(0) for k,v in ids.items())
        rng=np.random.default_rng(80013)
        draws=sum(weights[k]*paired[rng.choice(v,size=(10000,len(v)))].mean(1) for k,v in ids.items())
        teacher[key]={name:dict(gain=float(mix[i]),paired_95=np.quantile(draws[:,i],[.025,.975]).tolist())
                      for i,name in enumerate(("cheap_vs_parent","deployed_vs_parent","deployed_vs_cheap"))}
    out={}
    for arm in (*fit.ARMS,"pairedadditive"):
        seeds=[]
        for seed in fit.SEEDS:
            f=fit.frames(rows,seed)
            before,after=fit.context.model(seed,0),fit.trained(seed,arm)
            metrics=[]
            for ix in torch.arange(len(f)).split(12):
                ids=ix.tolist()
                baseline=fit.score(before,[f[i] for i in ids])
                new=fit.score(after,[f[i] for i in ids])
                old4=baseline.gather(1,inds[ix]);new4=new.gather(1,inds[ix])
                delta=(new4.softmax(1)-old4.softmax(1))*returns[ix]
                kl=baseline.exp()*(baseline.masked_fill(~baseline.isfinite(),0)-new.masked_fill(~new.isfinite(),0))
                chosen=new4.argmax(1);orig=old4.argmax(1)
                rank=returns[ix].gather(1,chosen[:,None])-returns[ix].gather(1,orig[:,None])
                metrics.extend(torch.stack([delta.sum(1),rank[:,0],(chosen!=orig).float(),kl.sum(1)],1).tolist())
            seeds.append(metrics)
        avg=np.array(seeds).mean(0);split={}
        for valid,group in ((False,"fit"),(True,"heldout")):
            byop={op:[i for i,r in enumerate(rows) if r["op"]==op and r["validation"]==valid] for op in weights}
            mean=sum(weights[k]*avg[v].mean(0) for k,v in byop.items())
            split[group]=dict(zip(("expected_gain_in_four","greedy_gain_in_four","choice_changed","full_policy_kl"),mean.tolist()))
        out[arm]=split
    fit.bank.league.v1.save(fit.bank.OUT/"fit-transfer.json",dict(results=out,two_draw_teacher_comparison=teacher,
        note="Estimated improvement against exact-deployment branch returns among the four observed actions, with the frozen league opponent weights. Fitting-set scores reuse targets and are optimistic. Every held-out observation uses separate fitting and validation rosters. These branches are conditional on the attempted order and seated continuations."))
    print(out,flush=True)


if __name__=="__main__":
    main()

