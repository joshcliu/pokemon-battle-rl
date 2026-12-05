"""Measure the reliability of terminal labels for the same three physical joint moves."""
from itertools import combinations

import numpy as np

import mb_competitive_final_ppo as study


def metrics(outcomes):
    n=len(outcomes)
    records=[]
    for count in range(1,n):
        values=[]
        for part in combinations(range(n),count):
            fit=list(part)
            test=sorted(set(range(n))-set(fit))
            total=outcomes[fit].sum(0)
            # The first move is the deployed winner. argmax keeps it on ties.
            chosen=int(total.argmax())
            conservative=chosen if total[chosen]-total[0]>=2 else 0
            later=outcomes[test].mean(0)
            values.append([later[chosen]-later[0],later[conservative]-later[0],chosen!=0,
                        float(later[chosen]>later[0]) if chosen else 0.,
                        float(later[chosen]<later[0]) if chosen else 0.])
        records.append(np.mean(values,axis=0))
    return np.stack(records)


def summarize():
    data=study.data
    pos=data.read(study.OUT/"boards.json")
    labels={(r["index"],r["request"],r["draw"]):r for r in data.read(study.OUT/"returns.json")["rows"]}
    held=[r for r in pos if r["validation"]]
    assert len(held)==48
    rows=[]
    for row in held:
        for kind,b in row["picks"].items():
            same=[labels[row["index"],b["request"],j] for j in range(6)]
            assert all(p["digest"]==b["digest"] for p in same)
            y=np.array([p["scores"] for p in same])
            rows.append(dict(kind=kind,index=row["index"],op=row["op"],request=b["request"],seed=row["seed"],
                        informative=int(np.count_nonzero(np.ptp(y,axis=1))),metrics=metrics(y).tolist()))
    columns=("gain","two_win_margin_gain","change","later_better_and_changed","later_worse_and_changed")
    summary={}
    md=["# How much information does a terminal rollout give joint PPO?","",
        "For each held-out position, the three joint commands start with the same game randomness. A draw is informative when different commands lead to different terminal scores for that draw. Choose with one to five draws, break ties toward the incumbent, and score on the unused draws. Every possible split is included. The interval resamples positions within each champion. This analysis uses privileged simulator access to estimate a training signal; the player has no access to these outcomes during a match.","",
        "| Positions | Draws used to choose | Overrides | Gain on unused draws, points [95%] | Gain requiring two extra wins, points [95%] |","|---|---:|---:|---:|---:|"]
    for kind in ("uniform","targeted"):
        group=[r for r in rows if r["kind"]==kind]
        rng=np.random.default_rng(732944)
        point=np.zeros((5,5))
        boot=np.zeros((16000,5,5))
        for op in study.CHAMPIONS:
            arr=np.array([r["metrics"] for r in group if r["op"]==op])
            assert len(arr)==24
            point+=.5*arr.mean(0)
            boot+=.5*arr[rng.integers(len(arr),size=(len(boot),len(arr)))].mean(1)
        conf=np.quantile(boot,[.025,.975],axis=0)
        info=sum(r["informative"] for r in group)
        silent=sum(r["informative"]==0 for r in group)
        summary[kind]=dict(total=len(group),informative_draws=info,draws=6*len(group),silent=silent,
            by_budget=[{col:dict(mean=point[i,j],ci=conf[:,i,j].tolist()) for j,col in enumerate(columns)} for i in range(5)])
        for i in range(5):
            def fmt(k):
                return f"{100*point[i,k]:+.2f} [{100*conf[0,i,k]:+.2f}, {100*conf[1,i,k]:+.2f}]"
            md.append(f"| {kind.capitalize()} | {i+1} | {point[i,2]:.1%} | {fmt(0)} | {fmt(1)} |")
    for kind,r in summary.items():
        md+=["",f"On {kind} positions, {r['informative_draws']} of {r['draws']} matched random draws produced different outcomes across the three orders. On {r['silent']} of {r['total']} boards all three orders had the same outcome on each of the six draws."]
    md+=["","The tables measure selection among three specified moves at one restored position. More draws per position and more distinct fitting positions trade off under a fixed simulation budget. The independent full-game evaluation measures what the learned policy can recover from its public observation.","",
         "[Source outcomes](returns.json) · [Terminal estimates](terminal-credit.json) · [Full-game PPO comparison](README.md)"]
    study.league.write_locked(study.OUT/"terminal-credit.json",dict(summary=summary,rows=rows))
    (study.OUT/"terminal-credit.md").write_text("\n".join(md)+"\n")
    print("\n".join(md[5:16]),flush=True)


if __name__=="__main__":
    summarize()

