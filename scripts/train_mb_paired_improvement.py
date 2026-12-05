"""Fit joint policies by relative-entropy regularized improvement from matched branch outcomes."""
import functools
import gzip
import json
import pickle
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

import mb_grounded_joint as policy
import mb_paired_improvement_bank as bank
import train_mb_contextual_pair as context
from train_mb_pair_ppo import init,optimizer

ARMS=("pairedcheap","paireddeployed")
TEACHER={"pairedcheap":"cheap","paireddeployed":"deployed"}
SEEDS=tuple(context.parent.SEEDS)


def checkpoint(seed,arm):
    return bank.RUN/"models"/f"{arm}-{seed}.pt"


def dataset():
    rows=[]
    for i,j in json.loads((bank.OUT/"inputs.json").read_text())["cases"]:
        with gzip.open(bank.frame_path(i,j),"rb") as stream:rows.append(pickle.load(stream))
    return rows


def frames(rows,seed):
    beta=context.warm.ei.fitted(seed)
    return [(r["raw"],torch.from_numpy(r["pairs"]).long(),torch.as_tensor(r["phi"]@beta,dtype=torch.float32),r["phi"]) for r in rows]


def score(model,fs):
    return policy.probabilities(model,fs,temperature=1.)[0].logits


@functools.lru_cache(maxsize=8)
def trained(seed,arm):
    model=context.model(seed,0)
    ck=torch.load(checkpoint(seed,arm),map_location="cpu",weights_only=True)
    assert (ck["seed"],ck["arm"])==(seed,arm)
    model.load_state_dict(ck["model"])
    return model.requires_grad_(False).eval()


def deployment(seed,own,foe,mode,arm):
    with patch.object(policy,"trained",lambda seed,_:trained(seed,arm)):
        return policy.policy(seed,own,foe,mode,0)


def fit(rows,seed,arm):
    dest=checkpoint(seed,arm)
    if dest.exists():return
    fs=frames(rows,seed)
    model=context.model(seed,0)
    model.backbone.base.vf_features_extractor.requires_grad_(False)
    model.backbone.base.value_net.requires_grad_(False)
    opt=optimizer(model)
    ix=[i for i,r in enumerate(rows) if not r["validation"]]
    val=[i for i,r in enumerate(rows) if r["validation"]]
    assert (len(ix),len(val))==(96,48)
    choices=torch.tensor(np.stack([r["chosen"] for r in rows]))
    labels=torch.tensor(np.stack([r[TEACHER[arm]] for r in rows]))
    w=json.loads((bank.league.OUT/"weights.json").read_text())["weights"]
    counts={op:sum(rows[i]["op"]==op for i in ix) for op in w}
    weights=torch.tensor([w[r["op"]]*len(ix)/counts[r["op"]] for r in rows],dtype=torch.float32)
    before=[]
    with torch.no_grad():
        for i in range(0,len(rows),16):
            lp=score(model,fs[i:i+16])
            before.extend([v[:len(f[1])].clone() for f,v in zip(fs[i:i+16],lp,strict=True)])
    prior4=torch.stack([v[ids] for v,ids in zip(before,choices,strict=True)])
    wanted=(prior4+4*labels).softmax(1)
    gen=torch.Generator().manual_seed(630792+seed)
    logs=[]
    for epoch in range(8):
        losses=[]
        for indices in torch.as_tensor(ix)[torch.randperm(len(ix),generator=gen)].split(12):
            ids=indices.tolist()
            new=score(model,[fs[i] for i in ids])
            old=pad_sequence([before[i] for i in ids],batch_first=True,padding_value=-torch.inf)
            legal=old.isfinite()
            assert torch.equal(legal,new.isfinite())
            logratio=old.masked_fill(~legal,0.)-new.masked_fill(~legal,0.)
            anchor=(old.exp()*logratio).sum(1)
            restrict=new.gather(1,choices[ids]).log_softmax(1)
            objective=(wanted[ids]*(wanted[ids].clamp_min(1e-20).log()-restrict)).sum(1)
            loss=(weights[ids]*(objective+anchor)).mean()
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],.5,error_if_nonfinite=True)
            opt.step();losses.append(float(loss.detach()))
        logs.append(float(np.mean(losses)))
    validation=[]
    with torch.no_grad():
        for ix in torch.as_tensor(val).split(12):
            ids=ix.tolist()
            lp=score(model,[fs[i] for i in ids]).gather(1,choices[ids])
            for pos,i in enumerate(ids):
                r=rows[i]
                chosen=int(lp[pos].argmax());base=int(prior4[i].argmax())
                validation.append(dict(sim=r["sim"],op=r["op"],own=r["own"],foe=r["foe"],choice=chosen,
                    warm=base,changed=chosen!=base,delta=float(r["deployed"][chosen]-r["deployed"][base]),
                    cheap_delta=float(r["cheap"][chosen]-r["cheap"][base])))
    policy.atomic(dest,dict(model=model.state_dict(),seed=seed,arm=arm))
    bank.league.v1.save(bank.OUT/f"{arm}-{seed}.json",dict(epochs=logs,validation=validation))


def main():
    init()
    if not json.loads((bank.OUT/"pilot-decision.json").read_text())["advance"]:
        bank.league.v1.save(bank.OUT/"screen-decision.json",dict(advance=False,reason="pilot gate"))
        return
    rows=dataset()
    bank.league.write_locked(bank.OUT/"fit-inputs.json",dict(
        sources={str(p.relative_to(bank.league.ROOT)):bank.league.v1.filehash(p) for p in [
            bank.league.ROOT/"scripts/train_mb_paired_improvement.py",bank.OUT/"data.json",bank.OUT/"protocol.md",
            *[context.warm.checkpoint(seed) for seed in SEEDS]]}))
    for s in SEEDS:
        for arm in ARMS:
            fit(rows,s,arm)
    w=json.loads((bank.league.OUT/"weights.json").read_text())["weights"]
    summary={}
    for arm in ARMS:
        all_seeds=[json.loads((bank.OUT/f"{arm}-{s}.json").read_text())["validation"] for s in SEEDS]
        groups={op:[i for i,r in enumerate(all_seeds[0]) if r["op"]==op] for op in w}
        delta=np.array([[r["delta"] for r in rr] for rr in all_seeds]).mean(0)
        change=float(np.mean([sum(r["changed"] for r in rr) for rr in all_seeds]))
        rng=np.random.default_rng(513622)
        boot=sum(w[op]*delta[rng.choice(ids,size=(10000,len(ids)))].mean(1) for op,ids in groups.items())
        gain=float(sum(w[op]*delta[ids].mean() for op,ids in groups.items()))
        summary[arm]=dict(gain=gain,paired_95=np.quantile(boot,[.025,.975]).tolist(),mean_changed=change)
    advance=any(r["gain"]>=.01 and r["mean_changed"]>=4 for r in summary.values())
    bank.league.v1.save(bank.OUT/"screen-decision.json",dict(advance=advance,arms=summary))
    print(summary,"advance",advance,flush=True)


if __name__=="__main__":
    main()

