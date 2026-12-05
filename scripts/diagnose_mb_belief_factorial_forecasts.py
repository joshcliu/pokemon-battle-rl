"""Check that the two PPO interventions actually changed held-out forecast learning."""
import numpy as np
import torch

import eval_mb_belief_action_ppo as previous
import mb_belief_training_factorial as study

net,exp,data,league=study.net,study.exp,study.data,study.league


@torch.no_grad()
def measure(seed):
    rows=data.load_gzip(net.cache_file(seed))
    freq=np.ones((exp.CLASSES,exp.CLASSES),np.float32)
    for r in rows:
        a,b=r["y"]
        if not r["validation"] and min(a,b)>=0:freq[a,b]+=1
    held=[r for r in rows if r["validation"]]
    result={}
    for arm in study.ARMS[1:]:
        if arm in study.NEW:
            with study.scope(arm):
                model=net.frozen(seed,study.FULL,exp.UPDATES)
        else:
            model=net.frozen(seed,arm,exp.UPDATES)
        # Use the real held-out likelihood for every cell, including the no-loss arm.
        result[arm]=previous.forecast_metrics(net.metrics(model,held,freq))
    saved=data.read(exp.OUT/"forecast"/f"final-{seed}.json")[study.FULL]
    np.testing.assert_allclose([result[study.FULL][k] for k in ("loss","accuracy")],
                               [saved[k] for k in ("loss","accuracy")])
    league.write_locked(study.OUT/"forecast"/f"seed-{seed}.json",result)


def main():
    data.init();exp.pool(measure,list(data.SEEDS),4)
    tests=[data.read(study.OUT/"forecast"/f"seed-{s}.json") for s in data.SEEDS]
    stats={a:{k:float(np.mean([t[a][k] for t in tests])) for k in ("loss","accuracy","frequency_accuracy")} for a in study.ARMS[1:]}
    league.write_locked(study.OUT/"forecast.json",stats)
    lines=["# Did auxiliary supervision change prediction on unseen positions?","",
        "These are the 453 public positions on roster-disjoint validation fixtures. Likelihood includes partially observed turns. Exact-pair accuracy includes the 251 turns when both opposing commands were revealed. The five opponent types receive their league weights. Each entry averages the four trained checkpoints.","",
        "| PPO training condition | Negative log likelihood | Exact-pair accuracy |","|---|---:|---:|"]
    for a,name in zip(study.ARMS[1:],("Terminal PPO","Auxiliary loss only","Forecast input only","Both"),strict=True):
        lines.append(f"| {name} | {stats[a]['loss']:.3f} | {stats[a]['accuracy']:.2%} |")
    lines+=["","[Per-seed results by opponent](forecast/) · [Fresh full-game factorial](README.md)"]
    (study.OUT/"forecast.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()

