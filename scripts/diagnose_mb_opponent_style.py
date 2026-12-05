"""Check whether identifying the opponent could help public joint-response prediction."""
import argparse
from pathlib import Path

import numpy as np
import torch

import train_mb_joint_response as train

base=train.base
data=base.data
OUT=data.ROOT/"results/sketch5-mb-opponent-style"


def design(b,z,ix):
    x=b["x"][ix].float()
    # Preserve the training-only diagnostic's modest dimensionality.
    which=[0,1,3,4,5,7,8,9,10,11,13,14,15,16,17,19,20,23,25,28,29,34,39,40,41,42,43,44,45,46]
    return torch.cat((((z[ix]-b["prior"][ix].float())/3).clamp(-3,3)[...,None],
                      b["prior"][ix].float().clamp(-10,10)[...,None]/5,x[...,which]),-1)


def fit(b,z,ix,style):
    x=design(b,z,ix);ids=b["ids"][ix];y=b["y"][ix];ref=z[ix]
    w=base.importance(b,ix)[ix]
    op=b["op"][ix] if style else torch.zeros(len(ix),dtype=torch.long)
    tp=torch.zeros(5 if style else 1,x.size(-1),requires_grad=True)
    optimizer=torch.optim.LBFGS([tp],lr=.7,max_iter=45,line_search_fn="strong_wolfe")
    def closure():
        optimizer.zero_grad()
        delta=(x*tp[op,None,None,None,:]).sum(-1).clamp(-3,3)
        p=base.target_prob(ref+delta,ids,y)
        loss=(-p.clamp_min(1e-20).log()*w).mean()+.012*tp.square().sum(1).mean()
        loss.backward();return loss
    optimizer.step(closure)
    return tp.detach()


def assess(b,z,valid,params,style):
    rows=[]
    for ix in valid.split(32):
        op=b["op"][ix] if style else torch.zeros(len(ix),dtype=torch.long)
        score=z[ix]+(design(b,z,ix)*params[op,None,None,None,:]).sum(-1).clamp(-3,3)
        p=base.target_prob(score,b["ids"][ix],b["y"][ix])
        probs=base.dense_probs(score,b["ids"][ix])
        target=b["y"][ix,0]*47+b["y"][ix,1];sup=b["support"][ix]
        hit=(probs.flatten(1).argmax(1)==target)&sup
        rows.extend(zip(b["op"][ix].tolist(),sup.tolist(),(-p.clamp_min(1e-20).log()).tolist(),hit.tolist(),strict=True))
    weights=data.read(data.league.OUT/"weights.json")["weights"];by={}
    for j,op in enumerate(data.league.OPPONENTS):
        a=[r for r in rows if r[0]==j];ok=[r for r in a if r[1]]
        by[op]=dict(n=len(a),nll=float(np.mean([r[2] for r in ok])),top1=float(np.mean([r[3] for r in a])))
    return dict(by_opponent=by,weighted_nll=sum(w*by[o]["nll"] for o,w in weights.items()),weighted_top1=sum(w*by[o]["top1"] for o,w in weights.items()))


def main(seed):
    data.init();torch.set_num_threads(2)
    refs=(Path(__file__),OUT/"protocol.md",data.OUT/"data.json",base.checkpoint(seed))
    data.league.write_locked(OUT/f"inputs-{seed}.json",{str(p.relative_to(data.ROOT)):data.league.v1.filehash(p) for p in refs})
    b=base.bank();z=train.logits(b,seed)
    groups=[r for r in data.fixture_bank() if not r["validation"]]
    ix=base.training_indices(b,groups,np.random.default_rng(792381+seed));held=b["held"].nonzero().flatten()
    output={}
    for name,style in (("shared",False),("known_style",True)):
        weights=fit(b,z,ix,style);val=assess(b,z,held,weights,style)
        output[name]=dict(weights=weights.tolist(),validation=val)
    original=data.read(data.OUT/f"prediction-{seed}.json")["comparison"]["learned"]
    data.league.v1.save(OUT/f"fit-{seed}.json",dict(seed=seed,original=original,models=output))
    print(seed,original["weighted_top1"],{k:r["validation"]["weighted_top1"] for k,r in output.items()},flush=True)


def report():
    rows=[data.read(OUT/f"fit-{s}.json") for s in data.SEEDS]
    means={}
    for k in ("original","shared","known_style"):
        metrics=[r["original"] if k=="original" else r["models"][k]["validation"] for r in rows]
        means[k]={m:float(np.mean([v[m] for v in metrics])) for m in ("weighted_top1","weighted_nll")}
    diff=means["known_style"]["weighted_top1"]-means["original"]["weighted_top1"]
    proceed=bool(diff>=.02)
    data.league.v1.save(OUT/"decision.json",dict(means=means,specialist_gain=diff,public_history_criterion=proceed))
    lines=["# Could learning opponent style improve move prediction?","",
        "| Model | Exact opposing pair | Supported joint log loss |","|---|---:|---:|"]
    for name,label in (("original","Original fitted mechanics"),("shared","One additional shared calibration"),("known_style","True opponent identity supplied")):
        lines.append(f"| {label} | {means[name]['weighted_top1']:.2%} | {means[name]['weighted_nll']:.4f} |")
    decision="met" if proceed else "fell below"
    lines+=["",f"Knowing the opponent changed exact-pair accuracy by {100*diff:+.2f} points relative to the fitted mechanics predictor. This {decision} the two-point threshold for pursuing an opponent classifier that only sees public history. The diagnostic uses the same roster-disjoint 996 decisions across four checkpoints.",
        "","[Prespecified diagnostic](protocol.md) · [Decision and fitted-model averages](decision.json)"]
    (OUT/"README.md").write_text("\n".join(lines)+"\n");print("\n".join(lines),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--seed",type=int,choices=data.SEEDS);args=ap.parse_args()
    if args.seed is None:report()
    else:main(args.seed)

