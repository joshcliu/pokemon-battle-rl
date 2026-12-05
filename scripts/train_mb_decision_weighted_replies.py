"""Compare uniform, targeted and shuffled training on the same observed enemy orders."""
import argparse
import functools
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_decision_relevance_data as study

prev,data,league,response=study.previous,study.data,study.league,study.previous.response


def flags(b):
    rows=[]
    for g in data.read(prev.SOURCE/"data.json")["fixtures"]:
        marked=data.load_gzip(study.path(g,g["rep"]))
        archive=data.load_gzip(data.filename(g,g["rep"]))
        assert marked["sim"]==archive["sim"]
        for y,r in zip(marked["rows"],archive["rows"],strict=True):
            assert y["request"]==r["request"] and y["actual"]==r["order"] and y["turn"]==r["turn"]
            rows.append((g["index"],y["changed"],min(2,int(y["turn"]>2)+int(y["turn"]>5))))
    assert torch.equal(b["fixture"],torch.tensor([r[0] for r in rows]))
    return torch.tensor([r[1] for r in rows]),torch.tensor([r[2] for r in rows])


def bootstrap(b,seed):
    groups=[r for r in data.fixture_bank() if not r["validation"]]
    rng=np.random.default_rng(671230+seed)
    inner=[];outer=[]
    for op in league.OPPONENTS:
        subset=[r for r in groups if r["op"]==op]
        perm=rng.permutation(len(subset));cut=max(2,len(perm)//6)
        inner.extend(subset[j] for j in perm[:cut]);outer.extend(subset[j] for j in perm[cut:])
    uniform=data.read(prev.OUT/f"forecast-{seed}.json")
    assert [r["index"] for r in inner]==uniform["inner"]
    response.training_indices(b,outer,rng)
    return response.training_indices(b,groups,rng),uniform["epochs"]


def shuffled(flags,turns,b,seed):
    result=flags.clone()
    gen=torch.Generator().manual_seed(933515+seed)
    for op in range(len(league.OPPONENTS)):
        for t in range(3):
            ids=(~b["held"]&b["support"]&(b["op"]==op)&(turns==t)).nonzero().flatten()
            result[ids]=flags[ids[torch.randperm(len(ids),generator=gen)]]
            assert result[ids].sum()==flags[ids].sum()
    return result


def updated(weights,op,ix,marked):
    factor=1+3*marked.float()
    result=weights.clone()
    for o in range(len(league.OPPONENTS)):
        group=op==o;used=ix[group[ix]]
        result[group]*=factor[group]/factor[used].mean()
        torch.testing.assert_close(result[used].sum(),weights[used].sum())
    return result


def path(arm,seed):return study.OUT/"models"/f"{arm}-{seed}.json"


def pack(model,arm,seed):
    def layer(m):return dict(weight=m.weight.detach().tolist(),bias=m.bias.detach().tolist())
    return dict(id=f"{arm}-{seed}",temperature=float(model.temperature.detach()),hidden=layer(model.hidden),output=layer(model.output))


def fit(seed):
    dest=study.OUT/f"forecast-{seed}.json"
    if dest.exists():return
    b=prev.bank();actual,turns=flags(b)
    ix,epochs=bootstrap(b,seed)
    weights=response.importance(b,ix)
    masks={study.FOCUS:actual,study.PLACEBO:shuffled(actual,turns,b,seed)}
    predictors={study.games.ARM:prev.Frozen(study.inc.ev.gate.fitted(seed))}
    checks={}
    for arm in (prev.ARM,study.FOCUS,study.PLACEBO):
        w=weights if arm==prev.ARM else updated(weights,b["op"],ix,masks[arm])
        with patch.object(response,"importance",lambda *_:w):
            model,curve,_=response.fit_epochs(b,ix,seed,epochs)
        params=pack(model,arm,seed)
        if arm==prev.ARM:
            archived=prev.model(seed)
            for key in ("temperature","hidden","output"):assert params[key]==archived[key],key
        else:league.write_locked(path(arm,seed),params)
        predictors[arm]=model
        checks[arm]=dict(epochs=epochs,last_loss=curve[-1],weight_sum=float(w[ix].sum()))
    metrics={}
    for label,mask in (("all",b["held"]),("sensitive",b["held"]&actual),("other",b["held"]&~actual)):
        ids=mask.nonzero().flatten()
        metrics[label]={arm:response.assess(model,b,ids) for arm,model in predictors.items()}
    league.write_locked(dest,dict(seed=seed,fit_observations=int((~b["held"]).sum()),uniform_weights_reproduced=True,
                  fits=checks,metrics=metrics))
    print(seed,epochs,{a:round(x["weighted_top1"],4) for a,x in metrics["sensitive"].items()},flush=True)


@functools.lru_cache(maxsize=8)
def model(arm,seed):return data.read(path(arm,seed))


def policy(seed,arm,own,foe,audit):
    if arm==study.games.ARM:return study.games.policy(seed,arm,own,foe,audit)
    if arm==prev.ARM:return prev.policy(seed,arm,own,foe,audit)
    assert arm in (study.FOCUS,study.PLACEBO)
    with patch.object(study.inc.ev.gate,"fitted",lambda s:model(arm,s)):
        return study.games.policy(seed,study.games.ARM,own,foe,audit)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--jobs",type=int,default=4);args=ap.parse_args()
    data.init()
    refs=[Path(__file__),study.OUT/"inputs.json",study.OUT/"labels.json",prev.OUT/"fit-lock.json",Path(response.__file__)]
    league.write_locked(study.OUT/"fit-inputs.json",{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    study.exp.pool(fit,list(data.SEEDS),min(4,args.jobs))

