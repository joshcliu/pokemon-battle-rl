"""Measure held-out opportunity created by the new tactical commands before ranking."""
from itertools import combinations
from pathlib import Path

import numpy as np

import train_mb_champion_proposal_coverage as fit

study,data,league,OUT=fit.study,fit.data,fit.league,fit.OUT


def main():
    boards=[r for r in data.read(OUT/"boards.json") if r["board"] and r["validation"]]
    ret={(g["index"],g["draw"]):g["scores"] for g in data.read(OUT/"returns.json")["rows"]}
    picks={g["index"]:g["picks"] for g in data.read(OUT/"branch-eval.json")["rows"]}
    groups=("Original two proposals","Frozen diversity rule","Mean-return PPO","Coverage-return PPO","All six available to the learner")
    stats=[]
    logs=[]
    splits=[(list(a),sorted(set(range(6))-set(a))) for a in combinations(range(6),3)]
    for r in boards:
        b=r["board"];idx=r["index"]
        y=np.array([ret[idx,d] for d in range(6)])
        menus=[[0,*[1+i for i in fit.SUBSETS[j]]] for j in picks[idx]]+[[*range(7)]]
        out=[];choices=[]
        for menu in menus:
            gains=[];chosen=[]
            for a,v in splits:
                k=menu[int(y[a][:,menu].mean(0).argmax())]
                gains.append(float((y[v,k]-y[v,0]).mean()));chosen.append(k)
            out.append(np.mean(gains));choices.append(chosen)
        stats.append(out)
        first=choices[-1][0]
        logs.append(dict(index=idx,own=r["own"],foe=r["foe"],seed=r["seed"],op=r["op"],turn=b["turn"],
            original=b["orders"][0],alternative=b["orders"][first],first_half_pick=first,
            select_gain=float((y[:3,first]-y[:3,0]).mean()),test_gain=float((y[3:,first]-y[3:,0]).mean()),
            novel=first>=3,menu_scores=out,pair_indices=picks[idx],orders=b["orders"],scores=y.tolist()))
    x=np.array(stats);point=np.zeros(5);boots=np.zeros((24000,5));rng=np.random.default_rng(614312)
    for op in study.CHAMPIONS:
        subset=x[[r["op"]==op for r in boards]]
        point+=.5*subset.mean(0);boots+=.5*subset[rng.integers(len(subset),size=(len(boots),len(subset)))].mean(1)
    relative=boots-boots[:,:1]
    ci=np.quantile(boots,[.025,.975],axis=0).T
    diffci=np.quantile(relative,[.025,.975],axis=0).T
    examples=[]
    for sign in (1,-1):
        q=next((g for g in logs if g["novel"] and g["select_gain"]>0 and g["test_gain"]*sign>0),None)
        if q:examples.append(q)
    lines=["# Do the additional commands offer repeatable wins?","",
        f"Each of the {len(boards)} held boards came from a separate game against one of the two search champions. Three simulator draws selected a command; three other draws scored it. Every balanced split was used. The last row measures the opportunity in the whole six-proposal pool. It allows four extra choices compared with a deployable pair.","",
        "| Candidates offered alongside the reference order | Gain vs reference, points [95%] | Difference vs original two proposals, points [95%] |","|---|---:|---:|"]
    for j,title in enumerate(groups):
        lines.append(f"| {title} | {100*point[j]:+.2f} [{100*ci[j,0]:+.2f}, {100*ci[j,1]:+.2f}] | {100*(point[j]-point[0]):+.2f} [{100*diffci[j,0]:+.2f}, {100*diffci[j,1]:+.2f}] |")
    lines+=["","The examples use the first locked novel command with a positive first-half gain for each available direction on the independent second half.","",
            "| Our team / their team | Opponent and turn | Reference | Additional candidate | First three / independent three, points |","|---|---|---|---|---:|"]
    for q in examples:lines.append(f"| {Path(q['own']).stem} / {Path(q['foe']).stem} | {q['op']}, turn {q['turn']} | {q['original']} | {q['alternative']} | {100*q['select_gain']:+.0f} / {100*q['test_gain']:+.0f} |")
    lines+=["","[All commands and per-draw scores](pool-audit.json) · [Full-game league experiment](README.md)"]
    league.write_locked(OUT/"pool-audit.json",dict(groups=groups,point=point.tolist(),interval=ci.tolist(),paired_ci=diffci.tolist(),boards=logs))
    (OUT/"pool-audit.md").write_text("\n".join(lines)+"\n");print("\n".join(lines),flush=True)


if __name__=="__main__":main()

