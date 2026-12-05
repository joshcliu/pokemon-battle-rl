"""Determine whether the held-out supervision actually asks the actor to change its turn."""
import json
import numpy as np
import torch
import train_mb_paired_improvement as fit


@torch.no_grad()
def main():
    fit.init()
    rows=fit.dataset()
    bank=fit.bank
    cases=json.loads((bank.OUT/"inputs.json").read_text())["cases"]
    keep=[i for i,r in enumerate(rows) if r["validation"]]
    rr=[rows[i] for i in keep]
    choices=torch.tensor(np.stack([r["chosen"] for r in rr]))
    y=[]
    for n in keep:
        i,j=cases[n]
        y.append(json.loads((bank.RUN/"branches"/f"{i}-{j}.json").read_text())["deployed"])
    y=np.asarray(y)
    weights=json.loads((bank.league.OUT/"weights.json").read_text())["weights"]
    groups={op:[i for i,r in enumerate(rr) if r["op"]==op] for op in weights}
    rng=np.random.default_rng(629175)
    draws={op:rng.choice(ids,size=(10000,len(ids))) for op,ids in groups.items()}
    accum={}
    learned=[]
    for seed in fit.SEEDS:
        model=fit.context.model(seed,0);fs=fit.frames(rr,seed)
        prior=torch.cat([fit.score(model,[fs[j] for j in ix.tolist()]).gather(1,choices[ix]) for ix in torch.arange(len(rr)).split(12)]).numpy()
        orig=prior.argmax(1);n=np.arange(len(rr))
        model_moves=np.array([r["choice"] for r in json.loads((bank.OUT/f"paireddeployed-{seed}.json").read_text())["validation"]])
        target=(prior+4*y.mean(1)).argmax(1)
        new=target!=orig
        learned.append(dict(seed=seed,teacher_changed=int(new.sum()),learner_changed=int((model_moves!=orig).sum()),
            learner_agreed_with_changed_teacher=int(((model_moves==target)&new).sum())))
        for k in (4,8,16,"direct"):
            states=[]
            for choose,hold in ((slice(0,2),slice(2,4)),(slice(2,4),slice(0,2))):
                target=y[:,choose].mean(1)
                select=target.argmax(1) if k=="direct" else (prior+k*target).argmax(1)
                score=y[:,hold].mean(1)
                states.append(np.stack((select!=orig,score[n,select]-score[n,orig]),1))
            accum.setdefault(k,[]).append(np.mean(states,axis=0))
    result={}
    for k,ary in accum.items():
        v=np.mean(ary,0)
        mean=sum(weights[op]*v[ids].mean(0) for op,ids in groups.items())
        bootstrap=sum(weights[op]*v[draws[op],1].mean(1) for op in weights)
        result[k]=dict(change=float(mean[0]),gain=float(mean[1]),paired_95=np.quantile(bootstrap,[.025,.975]).tolist())
    out=dict(heldout=len(rr),training_target_recovery=learned,heldout_teacher=result,
        note="Four-draw teacher recovery is descriptive and uses the same labels that define the teacher. The concentration sweep selects with two deployed draws and scores on the other two, then reverses the split. No new policy was selected on these data.")
    bank.league.v1.save(bank.OUT/"teacher-opportunity.json",out)
    print(out,flush=True)


if __name__=="__main__":
    main()

