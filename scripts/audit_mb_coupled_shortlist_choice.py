"""Locate where each learned two-stage policy loses value on held champion boards."""
from pathlib import Path

import numpy as np
import torch

import mb_coupled_shortlist_choice as study

data,source,OUT=study.data,study.source,study.OUT


@torch.no_grad()
def main():
    boards=[r for r in data.read(source.OUT/"boards.json") if r["board"] and r["validation"]]
    study.s.old.exp.pool(study.recover,[r for r in boards if not study.boardfile(r["index"]).exists()],12)
    outcomes={(r["index"],r["draw"]):r["scores"] for r in data.read(source.OUT/"returns.json")["rows"]}
    records=[]
    for row in boards:
        i=row["index"]
        inp=data.load_gzip(study.boardfile(i))
        scores=np.array([outcomes[i,d] for d in range(6)])
        coverage=study.proposals.rewards(scores)[1]
        base=scores[:,0].mean()
        result={}
        for arm in (study.SEPARATE,study.JOINT):
            model=study.trained(row["seed"],arm)
            subset=int(model.proposal(torch.from_numpy(inp["p"]),torch.from_numpy(inp["start"])).argmax())
            slot=int(model.choice(torch.from_numpy(inp["q"]))[subset].argmax())
            options=[0,*(study.SUBSETS[subset]+1).tolist()];pick=options[slot]
            ids=row["board"]["actions"]
            result[arm]=dict(subset=subset,selected=pick,order=row["board"]["orders"][pick],
                            actually_changed=ids[pick]!=ids[0],gain=scores[:,pick].mean()-base,
                            independent_selection_gain=coverage[subset])
        records.append(dict(index=i,op=row["op"],seed=row["seed"],own=Path(row["own"]).stem,foe=Path(row["foe"]).stem,
                            reference=row["board"]["orders"][0],policies=result))
    arms=(study.SEPARATE,study.JOINT)
    point=np.zeros((2,2));boot=np.zeros((16000,2,2));rng=np.random.default_rng(316892)
    for op in source.CHAMPIONS:
        vals=np.array([[[r["policies"][a][k] for k in ("gain","independent_selection_gain")] for a in arms]
                       for r in records if r["op"]==op])
        assert len(vals)==32
        point+=.5*vals.mean(0);boot+=.5*vals[rng.integers(len(vals),size=(len(boot),len(vals)))].mean(1)
    ci=np.quantile(boot,[.025,.975],axis=0).transpose(1,2,0)
    delta=point[1]-point[0];delta_ci=np.quantile(boot[:,1]-boot[:,0],[.025,.975],axis=0).T
    study.league.write_locked(OUT/"held-decisions.json",dict(records=records,point=point.tolist(),ci=ci.tolist(),
                                                             joint_difference=delta.tolist(),joint_ci=delta_ci.tolist()))
    text=["# Can the final policy recognize a useful offer?","",
          "These 64 positions came from 64 separate games on held tournament rosters, split equally between the two search champions. Each chosen command and the original fallback received the same six simulator draws. The independent chooser used three draws to choose and the other three to score, averaged over every balanced split. This diagnostic reuses the held boards from the earlier proposal study. The 128 full games are the prospective comparison.","",
          "| Training | Changed physical command | Actual chooser gain over fallback, points [95%] | Same offer, independent simulator chooser, points [95%] |",
          "|---|---:|---:|---:|"]
    def pct(x,interval):
        return f"{100*x:+.2f} [{100*interval[0]:+.2f}, {100*interval[1]:+.2f}]"
    for i,a in enumerate(arms):
        count=sum(r["policies"][a]["actually_changed"] for r in records)
        text.append(f"| {('Separate','Joint')[i]} | {count} / 64 | {pct(point[i,0],ci[i,0])} | {pct(point[i,1],ci[i,1])} |")
    text+=["",f"Joint minus separate training with the actual chooser was {pct(delta[0],delta_ci[0])} points. Holding the chooser rule fixed to the independent simulation comparison changed the estimate to {pct(delta[1],delta_ci[1])} points.","",
           "[Every physical choice, roster pair and terminal difference](held-decisions.json) · [Fresh full-game comparison](README.md)"]
    (OUT/"held-decisions.md").write_text("\n".join(text)+"\n");print("\n".join(text),flush=True)


if __name__=="__main__":
    data.init();main()

