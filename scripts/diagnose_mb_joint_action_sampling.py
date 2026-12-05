"""Check whether sampling the trained joint policy beats deploying its highest-probability order."""
import numpy as np

import mb_belief_actor_play as play

exp,data,league = play.exp,play.data,play.league


def main():
    records=data.read(exp.OUT / "branch-learning" / f"step-{exp.UPDATES}.json")["fixtures_and_orders"]
    arms=("incumbent",*exp.ARMS)
    options=("greedy","half_temperature","training_temperature")
    rows=[]
    for r in records:
        q=np.mean(r["outcomes"],axis=0)
        baseline=q[int(np.argmax(r["baseline"]))]
        per={}
        for arm in arms:
            p=np.asarray(r["baseline"] if arm=="incumbent" else r["arms"][arm]["probabilities"])
            half=p*p;half/=half.sum()
            per[arm]=[q[p.argmax()]-baseline,half@q-baseline,p@q-baseline]
        rows.append(dict(index=r["index"],key=r["key"],op=r["op"],v=[x for a in arms for x in per[a]]))
    estimates=exp.actor.breadth.payoff.paired(rows)
    by={a:dict(zip(options,estimates[i*3:i*3+3],strict=True)) for i,a in enumerate(arms)}
    league.write_locked(exp.OUT/"action-sampling.json",dict(metrics=by,reference="greedy_incumbent",rows=rows))
    lines=["# Does sampling allied commands improve their measured win score?", "",
      "Each cell measures expected terminal win score relative to the deployed greedy incumbent on 64 held-out positions. Each of the four candidate commands has eight matched terminal draws. Sampling at half the training temperature squares and renormalizes the saved action probabilities. Here only the first command changes, followed by incumbent play. These are diagnostics on the four measured commands.", "",
      "| Policy | Greedy | Half temperature | Training temperature |","|---|---:|---:|---:|"]
    for arm,title in zip(arms,("Incumbent","Terminal PPO","Belief PPO","Paired belief PPO"),strict=True):
        vals=[]
        for k in options:
            v=by[arm][k];lo,hi=v["interval"]
            vals.append(f"{100*v['mean']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]")
        lines.append(f"| {title} | "+" | ".join(vals)+" |")
    lines+=["","Units are win percentage points. Intervals resample whole fixtures within the two archived champions. The main full-game evaluation uses greedy moves from the full eight-candidate shortlist.", "",
            "[Exact outcomes and paired estimates](action-sampling.json) · [Training curves](branch-learning.md)"]
    (exp.OUT/"action-sampling.md").write_text("\n".join(lines)+"\n")
    print(by,flush=True)


if __name__=="__main__":
    main()

