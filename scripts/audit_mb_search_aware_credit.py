"""Test what each subset-return label selects on unseen continuation draws."""
from itertools import combinations
from pathlib import Path

import numpy as np

import mb_search_aware_proposals as study

data, league, OUT = study.data, study.league, study.OUT


def interval(x):
    return f"{100*x['mean']:+.2f} [{100*x['interval'][0]:+.2f}, {100*x['interval'][1]:+.2f}]"


def main():
    cases = data.read(OUT/"returns.json")["rows"]
    executed = {r["index"]: np.asarray(r["executed"]) for r in cases}
    winners = {r["index"]:r["actions"] for r in cases}
    raw = {r["index"]:np.asarray(r["scores"]) for r in data.read(study.study.OUT/"returns.json")["rows"]}
    by_split = {False:[], True:[]}
    keys = ("either", "executed", "difference")
    groups = ("all", "search champions", "other three")
    draws = set(range(6))
    for row in data.read(study.study.OUT/"boards.json"):
        i = row["index"]
        y = executed[i]
        proposed = raw[i][:,row["outside"]][:,np.array(study.SUBSETS)].mean(axis=-1)
        gains = []
        for cut in combinations(range(6), 3):
            fit = list(cut)
            test = sorted(draws-set(cut))
            a = int(proposed[fit].mean(0).argmax())
            b = int(y[fit].mean(0).argmax())
            v = y[test].mean(0)
            gains.append((v[a]-v[0], v[b]-v[0], v[b]-v[a]))
        n_moves = len(set(map(tuple,winners[i])))
        by_split[row["validation"]].append(dict(index=i, op=row["op"], variable=n_moves>1, vals=np.mean(gains,axis=0)))
    weights = data.read(league.OUT/"weights.json")["weights"]
    result={}
    for held,rows in by_split.items():
        result[str(held)] = {}
        for group in groups:
            opponents = [op for op in weights if group=="all" or op.startswith("champion")==(group=="search champions")]
            total = sum(weights[op] for op in opponents)
            rng = np.random.default_rng(290055)
            point = np.zeros(3)
            boot = np.zeros((24000,3))
            for op in opponents:
                x = np.array([r["vals"] for r in rows if r["op"]==op])
                w = weights[op]/total
                point += w*x.mean(0)
                boot += w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
            relevant = [r for r in rows if r["op"] in opponents]
            result[str(held)][group] = dict(boards=len(relevant), variable=sum(r["variable"] for r in relevant),
                **{k:dict(mean=float(point[j]),interval=np.quantile(boot[:,j],[.025,.975]).tolist()) for j,k in enumerate(keys)})
    table=["# When do joint proposal labels give the learner a real decision?", "",
        "From each board we tried every two-of-four shortlist. The default pair contains the original proposer’s top two suggestions. For this diagnostic, both selectors can inspect three terminal draws, with ties resolved toward the first subset. We score the move search executes on the other three draws and average all 20 splits. This measures the supervision available to a learner. It does not measure the performance of a deployed policy.","",
        "| Split | Opponents | Boards with multiple possible moves / total | Choosing by average return of the two proposals | Choosing by return of executed move | Paired difference, points [95%] |",
        "|---|---|---:|---:|---:|---:|"]
    for held,title in ((False,"Fitting"),(True,"Held-out")):
        for group in groups:
            entry=result[str(held)][group]
            table.append("| "+" | ".join([title,group,f"{entry['variable']} / {entry['boards']}",*[interval(entry[k]) for k in keys]])+" |")
    table+=["","The public planner alone identifies a board where every shortlist selects the same move, before any expensive terminal rollout. Such a position supplies exactly zero return advantage for changing the shortlist. The reported whole-board estimates retain these positions. A follow-up can screen for variation on training rosters while preserving ordinary full games for evaluation.","",
       "[Exact moves and repeated-draw returns](returns.json) · [Learned PPO controls](README.md)"]
    (OUT/"credit.md").write_text("\n".join(table)+"\n")
    league.write_locked(OUT/"credit.json",result)
    print("\n".join(table[4:]),flush=True)


if __name__=="__main__":
    main()

