"""Compare the value of one, two or four natural continuation draws with the test draws fixed."""
import itertools
from pathlib import Path

import numpy as np

import mb_natural_payoffs as natural
import train_mb_joint_payoff as payoff

BUDGETS=(1,2,4)


def gains(draws):
    measured = {n:[] for n in BUDGETS}
    for fitting, tests in ((draws[:4],draws[4:]),(draws[4:],draws[:4])):
        fresh = tests.mean(0)
        for n in BUDGETS:
            for subset in itertools.combinations(range(4),n):
                means = fitting[list(subset)].mean(0)
                chosen = int(means.argmax())
                measured[n].append(fresh[chosen]-fresh[0])
    results = [np.mean(measured[n]) for n in BUDGETS]
    return [*results,results[-1]-results[0],results[-1]-results[1]]


def main():
    source=payoff.data.read(natural.OUT/"natural.json")["outcomes"]
    matrix=payoff.data.read(payoff.study.OUT/"matrix.json")
    boards=[dict(index=r["index"],key=k,op=r["op"],v=gains(np.asarray(source[f"{r['index']}-{k}"])))
            for r in matrix if r["validation"] for k in r["boards"]]
    metrics=dict(zip(("one","two","four","four_minus_one","four_minus_two"),payoff.paired(boards),strict=True))
    previous=payoff.data.read(natural.OUT/"transfer.json")["metrics"]["natural_to_natural"]
    np.testing.assert_allclose(metrics["four"]["mean"],previous["mean"])
    payoff.league.write_locked(natural.OUT/"draw-budget.json",dict(boards=boards,metrics=metrics,
                               source_hash=payoff.league.v1.filehash(natural.OUT/"natural.json")))
    lines=["# How many natural continuation draws help choose a joint move?","",
           f"Each of {len(boards)} held-out positions has four allied commands. Choose a command using one, two or four natural terminal draws per command, then score it on the same four unused draws across all methods. Rotate the two sets of four and average over every eligible subset. Ties favor the incumbent if its move shares the highest score. A draw scores half a win.","",
           "| Number of selection draws per command | Terminal gain over the incumbent command, points [paired 95%] |","|---:|---:|"]
    for n,k in zip(BUDGETS,("one","two","four"),strict=True):
        m=metrics[k];a,b=m["interval"]
        lines.append(f"| {n} | {100*m['mean']:+.2f} [{100*a:+.2f}, {100*b:+.2f}] |")
    d=metrics["four_minus_one"]
    lines+=["",f"Moving from one to four continuation draws per command changed the paired score by {100*d['mean']:+.2f} points [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}]. The interval resamples whole matchups within opponent. Reusing different subsets of one position never adds independent matchups to that interval.","",
            "These estimates measure label quality on the visited position. Learning a policy for new positions requires a separate comparison on full games.",
            "","[All draws and paired estimates](draw-budget.json) · [Exact teams and four commands at each position](../sketch5-mb-joint-payoff/matrix.json) · [Forced and natural replies](transfer.md)"]
    (natural.OUT/"draw-budget.md").write_text("\n".join(lines)+"\n")
    print(metrics,flush=True)


if __name__=="__main__":
    main()

