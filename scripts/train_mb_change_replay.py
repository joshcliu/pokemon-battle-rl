"""Rebalance the action-improvement loss toward state-specific teacher disagreements."""
import json
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
import train_mb_paired_improvement as shared

NAME="sketch5-mb-credit-replay"
OUT=shared.bank.league.ROOT/"results"/NAME
RUN=shared.bank.league.ROOT/"runs"/NAME
ARM="pairedreplay"


def fit(seed,rows):
    dest=shared.checkpoint(seed,ARM)
    if dest.exists():return
    model=shared.context.model(seed,0)
    model.backbone.base.vf_features_extractor.requires_grad_(False)
    model.backbone.base.value_net.requires_grad_(False)
    opt=shared.optimizer(model)
    fs=shared.frames(rows,seed)
    train=[i for i,r in enumerate(rows) if not r["validation"]]
    valid=[i for i,r in enumerate(rows) if r["validation"]]
    ids=torch.as_tensor(np.stack([r["chosen"] for r in rows]))
    labels=torch.as_tensor(np.stack([r["deployed"] for r in rows]))
    prior=[]
    with torch.no_grad():
        for start in range(0,len(fs),16):
            part=fs[start:start+16]
            prior.extend(p[:len(f[1])].clone() for p,f in zip(shared.score(model,part),part,strict=True))
    prior4=torch.stack([p[ix] for p,ix in zip(prior,ids,strict=True)])
    target=(prior4+4*labels).softmax(1)
    change=target.argmax(1)!=prior4.argmax(1)
    weights=json.loads((shared.bank.league.OUT/"weights.json").read_text())["weights"]
    w=torch.zeros(len(rows))
    balance=torch.ones(len(rows))
    counts={}
    for op,weight in weights.items():
        ix=torch.tensor([i for i in train if rows[i]["op"]==op])
        w[ix]=weight*len(train)/len(ix)
        counts[op]=[int(change[ix].sum()),len(ix)]
        if 0<counts[op][0]<len(ix):
            for group in (ix[change[ix]],ix[~change[ix]]):
                balance[group]=len(ix)/(2*len(group))
        assert abs(float(balance[ix].mean())-1)<1e-5
    gen=torch.Generator().manual_seed(630792+seed)
    for _ in range(8):
        for ix in torch.tensor(train)[torch.randperm(len(train),generator=gen)].split(12):
            fids=ix.tolist()
            newer=shared.score(model,[fs[i] for i in fids])
            old=pad_sequence([prior[i] for i in fids],batch_first=True,padding_value=-torch.inf)
            legal=old.isfinite()
            assert torch.equal(legal,newer.isfinite())
            anchor=(old.exp()*(old.masked_fill(~legal,0.)-newer.masked_fill(~legal,0.))).sum(1)
            pred=newer.gather(1,ids[ix]).log_softmax(1)
            teacher=(target[ix]*(target[ix].clamp_min(1e-20).log()-pred)).sum(1)
            loss=(w[ix]*(balance[ix]*teacher+anchor)).mean()
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],.5,error_if_nonfinite=True)
            opt.step()
    records=[]
    with torch.no_grad():
        for ix in torch.tensor(valid).split(12):
            proposed=shared.score(model,[fs[i] for i in ix.tolist()]).gather(1,ids[ix]).argmax(1)
            for i,chosen in zip(ix.tolist(),proposed.tolist(),strict=True):
                old=int(prior4[i].argmax());wanted=int(target[i].argmax())
                records.append(dict(sim=rows[i]["sim"],op=rows[i]["op"],own=rows[i]["own"],foe=rows[i]["foe"],chosen=chosen,
                    warm=old,wanted=wanted,changed=old!=chosen,delta=float(labels[i,chosen]-labels[i,old])))
    shared.policy.atomic(dest,dict(arm=ARM,seed=seed,model=model.state_dict()))
    shared.bank.league.v1.save(OUT/f"seed-{seed}.json",dict(training_disagreements=counts,validation=records))


def main():
    shared.init()
    b=shared.bank
    inputs=[OUT/"protocol.md",b.OUT/"verified.json",b.OUT/"teacher-opportunity.json",b.league.ROOT/"scripts/train_mb_change_replay.py"]
    b.league.write_locked(OUT/"inputs.json",{str(p.relative_to(b.league.ROOT)):b.league.v1.filehash(p) for p in inputs})
    rows=shared.dataset()
    for seed in shared.SEEDS:fit(seed,rows)
    rr=[json.loads((OUT/f"seed-{seed}.json").read_text())["validation"] for seed in shared.SEEDS]
    weights=json.loads((b.league.OUT/"weights.json").read_text())["weights"]
    delta=np.array([[r["delta"] for r in rs] for rs in rr]).mean(0)
    groups={op:[i for i,r in enumerate(rr[0]) if r["op"]==op] for op in weights}
    gain=float(sum(weights[op]*delta[ids].mean() for op,ids in groups.items()))
    rng=np.random.default_rng(513622)
    boot=sum(weights[op]*delta[rng.choice(ids,size=(10000,len(ids)))].mean(1) for op,ids in groups.items())
    changed=float(np.mean([sum(r["changed"] for r in rs) for rs in rr]))
    wanted=[r for rs in rr for r in rs if r["wanted"]!=r["warm"]]
    record=dict(gain=gain,paired_95=np.quantile(boot,[.025,.975]).tolist(),changed=changed,
          disagreements=len(wanted),recovered=sum(r["chosen"]==r["wanted"] for r in wanted),advance=gain>=.01 and changed>=4)
    b.league.v1.save(OUT/"decision.json",record)
    print(record,flush=True)


if __name__=="__main__":main()

