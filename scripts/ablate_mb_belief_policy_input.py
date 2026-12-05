"""Remove state-specific opponent forecasts from the already trained, selected PPO actor."""
import argparse
import functools
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import eval_mb_belief_action_ppo as original

exp,play,net,data,league=original.exp,original.play,original.net,original.data,original.league
NAME="sketch5-mb-belief-input-ablation"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
SOURCE=exp.ARMS[1]
ARMS=(SOURCE,"zero","fitting_mean")


@torch.no_grad()
def lock():
    refs=[Path(__file__),OUT/"protocol.md",exp.OUT/"checkpoint-lock.json",exp.OUT/"selection.json"]
    assert data.read(exp.OUT/"selection.json")["selected"]==SOURCE
    summaries={}
    for seed in data.SEEDS:
        model=net.frozen(seed,SOURCE,exp.UPDATES)
        rows=[r for r in data.load_gzip(net.cache_file(seed)) if not r["validation"]]
        values=[]
        for start in range(0,len(rows),32):
            b=net.batch(rows[start:start+32],False)
            _,z=model.forecast(b,model.encode(b));values.append(z)
        mean=torch.cat(values).mean(0)
        assert mean.shape==(64,) and len(rows)==1806
        summaries[seed]=dict(count=len(rows),value=mean.tolist())
        refs.append(net.ckpt(seed,SOURCE,exp.UPDATES))
    league.write_locked(OUT/"inputs.json",dict(checkpoints={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs},
                        matrix=exp.inputs()["matrix"],mean=summaries))


@functools.lru_cache(maxsize=4)
def mean(seed):
    return torch.tensor(data.read(OUT/"inputs.json")["mean"][str(seed)]["value"])


def policy(seed,arm,own,foe,audit):
    model=net.frozen(seed,SOURCE,exp.UPDATES)
    forecast=model.forecast
    def replaced(b,state):
        lp,z=forecast(b,state)
        if arm=="zero":
            return lp,torch.zeros_like(z)
        return lp,mean(seed).to(z).expand_as(z)
    def evaluate(b,use):
        assert use
        with patch.object(model,"forecast",replaced):
            return model(b,use)
    with patch.object(net,"frozen",lambda *_:evaluate):
        return play.policy(seed,SOURCE,exp.UPDATES,own,foe)


def path(r,a):
    return RUN/"games"/a/f"{r['index']}-{r['direction']}.json"


def game(t):
    with patch.object(exp.games,"RUN",RUN),patch.object(exp.games,"policy",policy):
        exp.games.game(t)


def games(jobs):
    matrix=data.read(OUT/"inputs.json")["matrix"]
    tasks=[(r,a) for r in matrix for a in ARMS[1:] if not path(r,a).exists()]
    rng=np.random.default_rng(7993147)
    exp.pool(game,[tasks[i] for i in rng.permutation(len(tasks))],jobs)


def report():
    assert all(int((RUN/(s+".status")).read_text())==0 for s in ("lock","games"))
    source=data.read(exp.OUT/"selection.json")
    rows=[]
    for r in source["fixtures"]:
        j=original.ARMS.index(SOURCE)
        reference=data.read(original.path(r,SOURCE))
        assert (reference["digest"],reference["score"])==(r["digests"][j],r["scores"][j])
        g=[reference,*[data.read(path(r,a)) for a in ARMS[1:]]]
        assert all(all(x[k]==r[k] for k in ("index","direction","own","foe","seed","op","sim","seat","lineup","opp_lineup")) for x in g)
        rows.append(dict(**{k:v for k,v in r.items() if k not in ("scores","digests")},scores=[x["score"] for x in g],
                         digests=[x["digest"] for x in g]))
    avg=np.zeros(3);boot=np.zeros((24000,3));rng=np.random.default_rng(19425708);by_op={}
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        subset=[r for r in rows if r["op"]==op]
        pairs=np.array([np.mean([r["scores"] for r in subset if r["index"]==i],0) for i in sorted({r["index"] for r in subset})])
        avg+=w*pairs.mean(0);boot+=w*pairs[rng.integers(len(pairs),size=(len(boot),len(pairs)))].mean(1)
        by_op[op]=pairs.mean(0).tolist()
    np.testing.assert_allclose(avg[0],source["scores"][SOURCE])
    metrics={}
    for i,a in enumerate(ARMS[1:],1):
        metrics[a]=dict(**original.contrast(boot,avg,i,0),changed=sum(r["digests"][i]!=r["digests"][0] for r in rows),
                        improved=sum(r["scores"][i]>r["scores"][0] for r in rows),worsened=sum(r["scores"][i]<r["scores"][0] for r in rows))
    league.write_locked(OUT/"comparison.json",dict(order=ARMS,scores=dict(zip(ARMS,avg.tolist())),paired=metrics,by_opponent=by_op,fixtures=rows))
    lines=["# Does PPO need the opponent forecast at the moment it acts?", "",
       "All three arms use the same belief-PPO weights, native lineups, search worlds and joint candidate moves. Only the expected opponent-action embedding delivered to the move scorer changes. This post-selection diagnostic reuses the 128 validation games on which belief PPO qualified for the frozen league.","",
       "| Forecast input | Weighted score | Change vs original, points [paired 95%] | Different transcripts / 128 | Improved / worsened outcomes |",
       "|---|---:|---:|---:|---:|",f"| Current public board | {avg[0]:.2%} | Reference | — | — |"]
    for i,(arm,title) in enumerate(zip(ARMS[1:],("All zeros","Mean on fitting positions"),strict=True),1):
        m=metrics[arm];lo,hi=m["interval"]
        lines.append(f"| {title} | {avg[i]:.2%} | {100*m['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] | {m['changed']} | {m['improved']} / {m['worsened']} |")
    lines+=["","A matching transcript means the two policies submitted identical actions throughout the entire battle. The comparison keeps the shared representation learned with the auxiliary forecast loss. A separately trained auxiliary-loss ablation is needed to isolate the effect of that training signal.","",
           "[Prespecified comparison](protocol.md) · [Exact roster pairs, checkpoints and constant embeddings](inputs.json) · [Individual lineups, outcomes and transcript hashes](comparison.json)"]
    (OUT/"README.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("lock","games","report"));p.add_argument("--jobs",type=int,default=20)
    a=p.parse_args();data.init()
    if a.stage=="games":games(a.jobs)
    elif a.stage=="lock":lock()
    else:report()

