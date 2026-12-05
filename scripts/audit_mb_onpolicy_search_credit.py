"""Evaluate the first update prospectively on the second cohort's native continuations."""
import numpy as np

import mb_onpolicy_search_credit as study

data,league,OUT=study.data,study.league,study.OUT


def summarize(rows):
    metrics=("pg","branch","anchor_probability","pg_probability","branch_probability","split_choice","signal")
    values=np.zeros(len(metrics));boot=np.zeros((16000,len(metrics)));rng=np.random.default_rng(9852632)
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        x=np.array([[r[k] for k in metrics] for r in rows if r["op"]==op])
        assert len(x)>0
        values+=w*x.mean(0);boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    return {k:dict(mean=float(values[j]),ci=np.quantile(boot[:,j],[.025,.975]).tolist()) for j,k in enumerate(metrics)},dict(
        mean=float(values[1]-values[0]),ci=np.quantile(boot[:,1]-boot[:,0],[.025,.975]).tolist())


def main():
    u=1
    labels=data.read(OUT/"counterfactuals-1.json")
    rows=[]
    for fixture,entry in zip(data.read(OUT/"inputs.json")["training"][u],labels,strict=True):
        if entry["games"]==0:continue
        i=fixture["index"];seed=fixture["seed"];ep=data.load_gzip(study.episode_path(study.BRANCH,u,i))
        b=ep["board"];log=ep["frames"][b["frame"]]
        assert b["digest"]==entry["digest"]
        y=np.array(entry["scores"])
        gain=y.mean(0)-y[:,0].mean()
        picks=[];soft=[]
        for arm in (study.PG,study.BRANCH):
            z=study.LOG_PRIOR+log["x"]@study.weights(arm,seed,u)
            prob=np.exp(z-np.logaddexp.reduce(z));picks.append(int(z.argmax()));soft.append(float(prob@gain))
        split=[]
        for k in range(3):
            other=[d for d in range(3) if k!=d];choice=int(y[other].mean(0).argmax())
            split.append(y[k,choice]-y[k,0])
        rows.append(dict(index=i,op=fixture["op"],seed=seed,own=fixture["own"],foe=fixture["foe"],orders=b["orders"],picks=picks,
              pg=gain[picks[0]],branch=gain[picks[1]],anchor_probability=np.exp(study.LOG_PRIOR)@gain,pg_probability=soft[0],branch_probability=soft[1],
              split_choice=float(np.mean(split)),signal=float(np.ptp(y.mean(0))>0),physical_changes=[b["actions"][k]!=b["actions"][0] for k in picks]))
    summary,delta=summarize(rows)
    def pct(m):
        lo,hi=m["ci"];return f"{100*m['mean']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
    md=["# Did the first update choose better moves on the next cohort?","",
        f"The {len(rows)} boards came from new fitting matchups reached by the first counterfactual PPO update. We used the native outcomes of three matched continuations per distinct physical move. All evaluated first-update checkpoints predate those games. Update two was allowed to train on the same labels afterward. This diagnostic isolates single-turn credit on visited changeable positions.","",
        "| Decision rule | Gain over the original anchor shortlist, weighted points [95%] |","|---|---:|",
        f"| Greedy on-policy PPO | {pct(summary['pg'])} |",f"| Greedy on-policy PPO plus matched outcomes | {pct(summary['branch'])} |",
        f"| Select on two draws, score on the remaining draw | {pct(summary['split_choice'])} |","",
        f"The paired change for matched-outcome PPO versus terminal-only PPO was {pct(delta)} points. The logged greedy choices physically changed the deployed order on {sum(r['physical_changes'][0] for r in rows)} and {sum(r['physical_changes'][1] for r in rows)} boards respectively.",
        "","[Individual physical choices and roster pairs](prospective-turns.json) · [Full games](README.md)"]
    league.write_locked(OUT/"prospective-turns.json",dict(boards=rows,summary=summary,paired=delta))
    (OUT/"prospective-turns.md").write_text("\n".join(md)+"\n");print("\n".join(md),flush=True)


if __name__=="__main__":main()

