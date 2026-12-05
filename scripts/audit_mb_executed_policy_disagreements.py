"""Estimate repeatable credit at disagreements between the two deployed full-game players."""
from itertools import combinations
from pathlib import Path

import numpy as np

import mb_search_aware_proposals as study

data, league, OUT = study.data, study.league, study.OUT


def main():
    previous = {r["index"]:np.asarray(r["scores"])[:,0] for r in data.read(study.study.OUT/"returns.json")["rows"]}
    newer = {r["index"]:r for r in data.read(OUT/"returns.json")["rows"]}
    rows = data.read(study.study.OUT/"boards.json")
    draws=set(range(6))
    traces=[]
    for r in rows:
        case=newer[r["index"]]
        actions=[r["actions"][0],case["actions"][0]]
        matched=np.column_stack((previous[r["index"]],np.asarray(case["executed"])[:,0]))
        if actions[0]==actions[1]:
            np.testing.assert_array_equal(matched[:,0],matched[:,1])
        # Ties stay with the deployed 65.94% challenger.
        y=matched[:,::-1]
        gain=np.mean([(y[test,int(y[fit].mean(0).argmax())]-y[test,0]).mean()
                      for a in combinations(range(6),3) for fit,test in [(list(a),sorted(draws-set(a)))]])
        traces.append(dict(index=r["index"],validation=r["validation"],op=r["op"],seed=r["seed"],
                    own=r["own"],foe=r["foe"],turn=r["turn"],actions=actions,changed=actions[0]!=actions[1],
                    scores=matched.tolist(),gain=float(gain),old_minus_new=float((matched[:,0]-matched[:,1]).mean())))
    result={}
    weights=data.read(league.OUT/"weights.json")["weights"]
    for held in (False,True):
        group=[r for r in traces if r["validation"]==held]
        point=np.zeros(2)
        boot=np.zeros((24000,2))
        rng=np.random.default_rng(346221)
        for op,w in weights.items():
            x=np.array([[r["gain"],r["old_minus_new"]] for r in group if r["op"]==op])
            point+=w*x.mean(0)
            boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
        result[str(held)]=dict(games=len(group),different=sum(r["changed"] for r in group),gain=point[0],
                interval=np.quantile(boot[:,0],[.025,.975]).tolist(),old_minus_new=point[1],
                old_minus_new_interval=np.quantile(boot[:,1],[.025,.975]).tolist())
    lines=["# Where the two deployed players submit different joint orders","",
        "At the same recorded turn we compared the orders played by the 63.94% incumbent and the 65.94% challenger. Each move was followed by the same frozen six-order continuation policy under six matched draws. In this diagnostic, the selector sees three terminal draws and defaults to the challenger in a tie. It is scored on the other three. Both players use public information for their own decisions. Inspecting both search outputs is an offline diagnostic and requires more work than the league's single search budget.","",
        "| Split | Different orders / boards | Gain from selection vs always using the challenger, points [95%] | Always using the incumbent minus the challenger |",
        "|---|---:|---:|---:|"]
    for held,title in ((False,"Fitting"),(True,"Held-out")):
        d=result[str(held)]
        lo,hi=d["interval"]
        a,b=d["old_minus_new_interval"]
        lines.append(f"| {title} | {d['different']} / {d['games']} | {100*d['gain']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] | {100*d['old_minus_new']:+.2f} [{100*a:+.2f}, {100*b:+.2f}] |")
    lines+=["","The comparison is conditional on these incumbent-visited positions. It describes the potential for choosing between two executed orders under the same continuation. A deployable choice rule would need to work from public observations under the normal compute budget and be tested from preview on fresh teams.","","[Every team, move and matched outcome](executed-disagreements.json) · [Joint proposal credit](credit.md) · [Frozen league and exact teams](../sketch5-mb-ppo-alternative-moves/league-comparison.md)"]
    (OUT/"executed-disagreements.md").write_text("\n".join(lines)+"\n")
    league.write_locked(OUT/"executed-disagreements.json",dict(results=result,fixtures=traces))
    print("\n".join(lines[4:8]),flush=True)


if __name__=="__main__":
    main()

