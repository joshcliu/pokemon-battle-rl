"""Compare unique board coverage at fixed policy architecture and fixed optimizer steps."""
import argparse
import functools
import json
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from unittest.mock import patch
import mb_command_coverage as bank
import train_mb_paired_improvement as common

ARMS=("coverage96","coverage288")


def checkpoint(seed,arm):
    return bank.RUN/"models"/f"{arm}-{seed}.pt"


def deployment(seed,own,foe,mode,arm):
    with patch.object(common,"checkpoint",checkpoint):
        return common.deployment(seed,own,foe,mode,arm)


def one(rows,seed,arm):
    dest=checkpoint(seed,arm)
    if dest.exists():return
    model=common.context.model(seed,0)
    model.backbone.base.vf_features_extractor.requires_grad_(False)
    model.backbone.base.value_net.requires_grad_(False)
    opt=common.optimizer(model)
    fs=common.frames(rows,seed)
    ids=torch.as_tensor(np.stack([r["chosen"] for r in rows]))
    y=torch.as_tensor(np.stack([r["deployed"] for r in rows]))
    train=torch.tensor([i for i,r in enumerate(rows) if not r["validation"]])
    valid=torch.tensor([i for i,r in enumerate(rows) if r["validation"]])
    assert len(valid)==40 and len(train)==int(arm.removeprefix("coverage"))
    old=[]
    with torch.no_grad():
        for start in range(0,len(rows),16):
            ff=fs[start:start+16]
            old.extend(p[:len(f[1])].clone() for p,f in zip(common.score(model,ff),ff,strict=True))
    priors=torch.stack([p[ix] for p,ix in zip(old,ids,strict=True)])
    target=(priors+4*y).softmax(1)
    weights=json.loads((bank.original.league.OUT/"weights.json").read_text())["weights"]
    counts={op:sum(rows[i]["op"]==op for i in train.tolist()) for op in weights}
    w=torch.tensor([weights[r["op"]]*len(train)/counts[r["op"]] for r in rows])
    rng=torch.Generator().manual_seed(630792+seed)
    steps=0
    for _ in range(2304//len(train)):
        for ix in train[torch.randperm(len(train),generator=rng)].split(12):
            ii=ix.tolist()
            logits=common.score(model,[fs[i] for i in ii])
            base=pad_sequence([old[i] for i in ii],batch_first=True,padding_value=-torch.inf)
            valid_actions=base.isfinite()
            assert torch.equal(valid_actions,logits.isfinite())
            kl=(base.exp()*(base.masked_fill(~valid_actions,0)-logits.masked_fill(~valid_actions,0))).sum(1)
            pred=logits.gather(1,ids[ix]).log_softmax(1)
            teacher=(target[ix]*(target[ix].clamp_min(1e-20).log()-pred)).sum(1)
            loss=(w[ix]*(teacher+kl)).mean()
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],.5,error_if_nonfinite=True)
            opt.step();steps+=1
    assert steps==192
    evaluated={}
    with torch.no_grad():
        for subset,index in (("fit",train),("validation",valid)):
            records=[]
            for ix in index.split(12):
                lp=common.score(model,[fs[i] for i in ix.tolist()]).gather(1,ids[ix])
                for i,a in zip(ix.tolist(),lp.argmax(1).tolist(),strict=True):
                    orig=int(priors[i].argmax());want=int(target[i].argmax())
                    records.append(dict(sim=rows[i]["sim"],op=rows[i]["op"],own=rows[i]["own"],foe=rows[i]["foe"],
                        warm=orig,wanted=want,selected=a,delta=float(y[i,a]-y[i,orig]),changed=a!=orig))
            evaluated[subset]=records
    common.policy.atomic(dest,dict(arm=arm,seed=seed,model=model.state_dict()))
    bank.original.league.v1.save(bank.OUT/f"{arm}-{seed}.json",dict(steps=steps,**evaluated))


def main():
    common.init()
    sets=json.loads((bank.OUT/"inputs.json").read_text())
    bank.original.league.write_locked(bank.OUT/"fit-inputs.json",dict(
        source=bank.original.league.v1.filehash(bank.original.league.ROOT/"scripts/train_mb_command_coverage.py"),
        data=bank.original.league.v1.filehash(bank.OUT/"data.json"),
        warm={s:bank.original.league.v1.filehash(common.context.warm.checkpoint(s)) for s in common.SEEDS}))
    weights=json.loads((bank.original.league.OUT/"weights.json").read_text())["weights"]
    summary={};vectors={}
    for arm,subset in zip(ARMS,("small","large"),strict=True):
        samples=[bank.read(s) for s in sets[subset]+sets["validation"]]
        for seed in common.SEEDS:one(samples,seed,arm)
        rr=[json.loads((bank.OUT/f"{arm}-{s}.json").read_text())["validation"] for s in common.SEEDS]
        groups={op:[i for i,r in enumerate(rr[0]) if r["op"]==op] for op in weights}
        rng=np.random.default_rng(695825)
        bootstrap={op:rng.choice(ids,size=(10000,len(ids))) for op,ids in groups.items()}
        def estimate(v):
            mean=float(sum(weights[op]*v[ids].mean() for op,ids in groups.items()))
            bs=sum(weights[op]*v[bootstrap[op]].mean(1) for op in groups)
            return dict(gain=mean,paired_95=np.quantile(bs,[.025,.975]).tolist())
        v=np.array([[r["delta"] for r in rs] for rs in rr]).mean(0)
        vectors[arm]=v
        asked=[r for rs in rr for r in rs if r["warm"]!=r["wanted"]]
        summary[arm]=dict(**estimate(v),changed=float(np.mean([sum(r["changed"] for r in rs) for rs in rr])),
                        requested=len(asked),recovered=sum(r["selected"]==r["wanted"] for r in asked))
    advance=any(r["gain"]>=.01 and r["changed"]>=4 for r in summary.values())
    out=dict(advance=advance,arms=summary,large_minus_small=estimate(vectors[ARMS[1]]-vectors[ARMS[0]]))
    bank.original.league.v1.save(bank.OUT/"decision.json",out);print(out,flush=True)


if __name__=="__main__":main()

