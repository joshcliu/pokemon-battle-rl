"""Compare recovery of requested command changes on fitted and roster-held-out boards."""
import json
import numpy as np
import torch
import train_mb_paired_improvement as fit
import train_mb_change_replay as replay


@torch.no_grad()
def main():
    fit.init()
    rows=fit.dataset()
    indices=torch.as_tensor(np.stack([r["chosen"] for r in rows]))
    labels=torch.as_tensor(np.stack([r["deployed"] for r in rows]))
    totals={}
    for seed in fit.SEEDS:
        frames=fit.frames(rows,seed)
        def probabilities(model):
            return torch.cat([fit.score(model,[frames[i] for i in ix.tolist()]).gather(1,indices[ix])
                              for ix in torch.arange(len(rows)).split(16)])
        base=probabilities(fit.context.model(seed,0))
        original=base.argmax(1)
        wanted=(base+4*labels).argmax(1)
        soft=(base+4*labels).softmax(1)
        # The full-policy KL gives the reference conditional distribution the mass of
        # these four actions. This is the exact free-tabular optimum of the original loss.
        optimum=(soft+base.exp()).argmax(1)
        for arm in ("paireddeployed",replay.ARM):
            logits=probabilities(fit.trained(seed,arm))
            learner=logits.argmax(1)
            for val,group in ((False,"fit"),(True,"validation")):
                mask=torch.tensor([r["validation"]==val for r in rows])&(wanted!=original)
                idx=torch.where(mask)[0]
                old=base[idx,wanted[idx]]-base[idx,original[idx]]
                new=logits[idx,wanted[idx]]-logits[idx,original[idx]]
                rec=totals.setdefault(arm,{}).setdefault(group,dict(requested=0,recovered=0,moved_toward=0,total_margin_gain=0.,
                    original_objective_changes=0,matched_original_objective_changes=0))
                rec["requested"]+=int(mask.sum());rec["recovered"]+=int((learner[idx]==wanted[idx]).sum())
                rec["moved_toward"]+=int((new>old).sum());rec["total_margin_gain"]+=float((new-old).sum())
                changed=torch.tensor([r["validation"]==val for r in rows])&(optimum!=original)
                rec["original_objective_changes"]+=int(changed.sum())
                rec["matched_original_objective_changes"]+=int(((learner==optimum)&changed).sum())
    for group in totals.values():
        for v in group.values():v["mean_logit_margin_gain"]=v.pop("total_margin_gain")/v["requested"]
    fit.bank.league.v1.save(replay.OUT/"fit-recovery.json",totals)
    print(totals,flush=True)


if __name__=="__main__":
    main()

