"""Remove the two-slot interaction from teaching returns, preserving both marginal effects."""
import json
from unittest.mock import patch
import numpy as np
import train_mb_paired_improvement as original

ARM="pairedadditive"


def main():
    original.init()
    bank=original.bank
    if not json.loads((bank.OUT/"pilot-decision.json").read_text())["advance"]:
        bank.league.v1.save(bank.OUT/"additive-decision.json",dict(advance=False,reason="pilot gate"))
        return
    rows=original.dataset()
    for row in rows:
        a,b,c,d=row["deployed"]
        interaction=(a-b-c+d)/4
        row["additive"]=row["deployed"]-interaction*np.array([1,-1,-1,1],dtype=np.float32)
    bank.league.write_locked(bank.OUT/"additive-inputs.json",dict(
        parent=bank.league.v1.filehash(bank.OUT/"fit-inputs.json"),
        source=bank.league.v1.filehash(bank.league.ROOT/"scripts/train_mb_factored_credit.py"),
        protocol=bank.league.v1.filehash(bank.OUT/"additive-protocol.md")))
    with patch.dict(original.TEACHER,{ARM:"additive"}):
        for s in original.SEEDS:original.fit(rows,s,ARM)
    weights=json.loads((bank.league.OUT/"weights.json").read_text())["weights"]
    deltas=[];gains=[];changes=[]
    for s in original.SEEDS:
        def vals(tag):
            return json.loads((bank.OUT/f"{tag}-{s}.json").read_text())["validation"]
        candidate,control=vals(ARM),vals("paireddeployed")
        assert len(candidate)==len(control)==48 and all(a["sim"]==b["sim"] for a,b in zip(candidate,control,strict=True))
        gains.append([r["delta"] for r in candidate])
        deltas.append([a["delta"]-b["delta"] for a,b in zip(candidate,control,strict=True)])
        changes.append(sum(r["changed"] for r in candidate))
    groups={op:[i for i,r in enumerate(candidate) if r["op"]==op] for op in weights}
    def estimate(arr):
        y=np.mean(arr,axis=0)
        rng=np.random.default_rng(513622)
        mean=sum(weights[op]*y[ids].mean() for op,ids in groups.items())
        bootstrap=sum(weights[op]*y[rng.choice(ids,size=(10000,len(ids)))].mean(1) for op,ids in groups.items())
        return dict(gain=float(mean),paired_95=np.quantile(bootstrap,[.025,.975]).tolist())
    relative=estimate(deltas);warm=estimate(gains);changed=float(np.mean(changes))
    result=dict(vs_full=relative,vs_warm=warm,mean_changed=changed,
        advance=relative["gain"]>=.01 and warm["gain"]>0 and changed>=4)
    bank.league.v1.save(bank.OUT/"additive-decision.json",result)
    print(result,flush=True)


if __name__=="__main__":
    main()

