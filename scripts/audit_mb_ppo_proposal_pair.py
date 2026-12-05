"""Compare the two actually offered PPO moves with the two displaced incumbent slots."""
from itertools import combinations
import numpy as np
import torch

import train_mb_ppo_alternative_moves as fit

study,data,league=fit.study,fit.data,fit.league


def diffkind(orders):
    def parts(order):return [x.strip().lower().split() for x in order.split(",")]
    a,b=map(parts,orders)
    differences=[(p,q) for p,q in zip(a,b,strict=True) if p!=q]
    if all(p[0]==q[0]=="move" and p[1]==q[1] and ("mega" in p)==("mega" in q) for p,q in differences):
        return "target_only"
    return "one_slot" if len(differences)==1 else "both_slots"


@torch.no_grad()
def main():
    data.init();rows=[];examples=[]
    splits=[(np.array(a),np.array(sorted(set(range(6))-set(a)))) for a in combinations(range(6),3)]
    for s in data.SEEDS:
        model=fit.trained(s)
        for r in fit.bank(s):
            if not r["validation"] or r["seed"]!=s:continue
            y=r["y"];rank=np.argsort(-model([r["frame"]])[0][0].numpy(),kind="stable")
            pools=[r["original"],r["outside"][:2],[r["outside"][int(i)] for i in rank[:2]]]
            score=[np.mean([fit.selected_gain(y,p,a,b) for a,b in splits]) for p in pools]
            bucket=np.zeros((3,2))
            alternatives=[0,*pools[-1]]
            for a,b in splits:
                j=alternatives[int(y[a][:,alternatives].mean(0).argmax())]
                if not j:continue
                kind=diffkind([r["orders"][0],r["orders"][j]])
                k=("target_only","one_slot","both_slots").index(kind)
                bucket[k]+=[1,(y[b,j]-y[b,0]).mean()]
            bucket/=len(splits)
            rows.append(dict(index=r["index"],op=r["op"],v=[*score,score[1]-score[0],score[2]-score[0],score[2]-score[1],*bucket.flatten()]))
            a,b=np.arange(3),np.arange(3,6)
            j=alternatives[int(y[a][:,alternatives].mean(0).argmax())]
            if j:
                examples.append(dict(index=r["index"],seed=s,own=r["own"],foe=r["foe"],turn=r["turn"],op=r["op"],
                               old=r["orders"][0],new=r["orders"][j],first=(y[a,j]-y[a,0]).mean(),second=(y[b,j]-y[b,0]).mean()))
    rng=np.random.default_rng(3420163);avg=np.zeros(12);boot=np.zeros((24000,12))
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        x=np.stack([r["v"] for r in rows if r["op"]==op]);avg+=w*x.mean(0)
        boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    metrics={k:dict(mean=float(avg[i]),interval=np.quantile(boot[:,i],[.025,.975]).tolist()) for i,k in enumerate(("tail","raw","updated","raw_minus_tail","updated_minus_tail","updated_minus_raw","retarget_fraction","retarget_gain","one_slot_fraction","one_slot_gain","both_slots_fraction","both_slots_gain"))}
    league.write_locked(study.OUT/"two-slot-coverage.json",dict(held_boards=len(rows),metrics=metrics,examples=examples))
    md=["# What do the two replacement shortlist slots buy?","",
        "On the same held-out boards, allow the incumbent’s chosen move and two alternatives. Pick one using three matched draws and score its advantage on the other three. Ties favor the incumbent. Average all twenty splits, then resample whole matchups within each opponent. Each pool gets the same number of shortlist slots. The original tail can include the move the incumbent already chose.","",
        "| Pair offered alongside the incumbent’s choice | Gain on independent terminal draws, points [95%] |","|---|---:|"]
    for k,title in (("tail","Original two tail slots"),("raw","Original PPO’s two outside proposals"),("updated","Updated PPO’s two outside proposals"),("updated_minus_tail","Updated outside proposals minus the two original slots")):
        m=metrics[k];lo,hi=m["interval"];md.append(f"| {title} | {100*m['mean']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] |")
    md+=["","The following examples use the first three draws to select a proposal and the last three to check it. They illustrate sampling variation on one turn; full games are scored separately.",""]
    from pathlib import Path
    for is_positive in (True,False):
        eligible=sorted((e for e in examples if (e["second"]>0)==is_positive),key=lambda e:e["index"])
        if eligible:
            e=eligible[0]
            md.append(f"- {Path(e['own']).stem} vs {Path(e['foe']).stem}, {e['op']}, seed {e['seed']}, turn {e['turn']}. Replacing `{e['old']}` with `{e['new']}` changed mean score by {100*e['first']:+.1f} points on the first three draws and {100*e['second']:+.1f} on the next three.")
    md+=["","[All measured commands and exact training rosters](boards.json) · [Full-game results](README.md)"]
    (study.OUT/"two-slot-coverage.md").write_text("\n".join(md)+"\n")
    print(metrics["updated_minus_tail"],flush=True)


if __name__=="__main__":main()

