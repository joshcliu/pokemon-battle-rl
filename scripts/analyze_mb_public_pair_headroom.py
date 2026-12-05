"""Estimate whether the two public commands contain a repeatable improvement."""
from itertools import combinations
import numpy as np
import train_mb_public_proposal_chooser as fit

study,data,league=fit.study,fit.data,fit.league


def main():
    source=fit.rows()
    splits=[(np.array(sorted(x)),np.array(sorted(set(range(6))-set(x)))) for x in combinations(range(6),3)]
    metrics={}
    rng=np.random.default_rng(190544)
    for h,name in ((False,"fitting"),(True,"held")):
        rows=[r for r in source if r["validation"]==h]
        vals=[]
        for r in rows:
            diff=r["y"]
            gain=np.mean([float(diff[a].mean()>0)*diff[b].mean() for a,b in splits])
            uptake=np.mean([diff[a].mean()>0 for a,b in splits])
            vals.append([gain,uptake,max(0.,diff.mean())])
        point=fit.average(rows,vals);boot=np.zeros((24000,3))
        for op,w in data.read(league.OUT/"weights.json")["weights"].items():
            x=np.array([v for r,v in zip(rows,vals,strict=True) if r["op"]==op])
            boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
        metrics[name]={k:dict(mean=float(point[j]),interval=np.quantile(boot[:,j],[.025,.975]).tolist())
                       for j,k in enumerate(("independent_gain","acceptance","in_sample_gain"))}
    league.write_locked(study.OUT/"headroom.json",metrics)
    md=["# Do the two public proposals contain repeatable wins?","",
        "For each board, select the challenger only if it wins more often over three paired simulator draws. Evaluate its terminal advantage on the three unused draws. Average all twenty ordered splits before resampling whole matchups within opponent. This diagnostic can use terminal continuations from the very board it scores. The deployed chooser sees only public features.","",
        "| Boards | Gain on independent draws, points [paired 95%] | Fraction of proposed changes taken | Apparent gain when all six draws both select and evaluate |","|---|---:|---:|---:|"]
    for k,title in (("fitting","128 fitting matchups"),("held","32 held-out matchups")):
        d=metrics[k];g=d["independent_gain"];lo,hi=g["interval"]
        md.append(f"| {title} | {100*g['mean']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] | {d['acceptance']['mean']:.2%} | {100*d['in_sample_gain']['mean']:+.2f} points |")
    md+=["","These are gains from a single branching decision followed by the same frozen continuation. Full-game performance is measured separately from native preview. [Paired continuations](returns.json) · [Deployed policies and full-game results](README.md)"]
    (study.OUT/"headroom.md").write_text("\n".join(md)+"\n")
    print(md[6:8],flush=True)


if __name__=="__main__":main()

