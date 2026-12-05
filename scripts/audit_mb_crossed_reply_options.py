"""Estimate which observed opposing pairs an allied counterfactual teacher would cover."""
from pathlib import Path

import numpy as np
import torch

import mb_crossed_allies as study
import train_mb_joint_response as fitted

data=study.data
KS=(1,2,3,5,8)


@torch.no_grad()
def main():
    data.init()
    torch.set_num_threads(2)
    bank=fitted.base.bank();groups=data.fixture_bank()
    seeds={r["index"]:r["seed"] for r in groups}
    selected=torch.tensor([seeds[int(i)] for i in bank["fixture"]])
    rows=[]
    for seed in data.SEEDS:
        z=fitted.logits(bank,seed)
        for idx in ((selected==seed)&bank["held"]).nonzero().flatten().split(32):
            probs=fitted.base.dense_probs(z[idx],bank["ids"][idx]).flatten(1)
            assert torch.allclose(probs.sum(1),torch.ones(len(idx)),atol=1e-5)
            # Use a stable tie break. Unsupported targets count as misses at every k.
            top=probs.argsort(dim=1,descending=True,stable=True)[:,:max(KS)]
            truth=bank["y"][idx,0]*47+bank["y"][idx,1]
            hit=(top==truth[:,None])&bank["support"][idx,None]
            for n,i in enumerate(idx):
                rows.append(dict(fixture=int(bank["fixture"][i]),seed=seed,op=data.league.OPPONENTS[int(bank["op"][i])],
                    supported=bool(bank["support"][i]),rank=(int(hit[n].nonzero()[0,0])+1 if hit[n].any() else None),
                    predicted_mass=[float(probs[n,top[n,:k]].sum()) for k in KS]))
    weights=data.read(data.league.OUT/"weights.json")["weights"]
    score=np.zeros(len(KS));predicted=np.zeros(len(KS));details={}
    for op,w in weights.items():
        sample=[r for r in rows if r["op"]==op]
        coverage=np.asarray([[(r["rank"] or 100)<=k for k in KS] for r in sample]).mean(0)
        mass=np.asarray([r["predicted_mass"] for r in sample]).mean(0)
        score+=w*coverage;predicted+=w*mass
        details[op]=dict(n=len(sample),empirical=coverage.tolist(),modeled=mass.tolist())
    out=dict(ranks=KS,weighted_actual=score.tolist(),weighted_predicted=predicted.tolist(),by_opponent=details,
        decisions=len(rows),fixtures=len(set(r["fixture"] for r in rows)),source=data.league.v1.filehash(Path(__file__)),
        panel="Original 64 roster-disjoint public-response validation matchups, both battle seeds. Match each fixture's candidate checkpoint seed. Rank the ordered joint response by its probability marginalized over eight public worlds.")
    data.league.v1.save(study.OUT/"reply-options.json",out)
    print(out,flush=True)


if __name__=="__main__":main()

