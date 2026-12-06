"""Compare eight- and twenty-world decisions on boards with independent terminal labels."""
from collections import Counter
from unittest.mock import patch

import numpy as np
import torch

import mb_disagreement_search_budget as s


def file(i):
    return s.RUN/"diagnostic"/f"{i}.json"


@torch.no_grad()
def decision(row):
    i=row["index"]
    match=s.data.Match(independent=True)
    try:
        s.league.league_opponent(match,row["op"],row["own"],row["foe"])
        match.reset(row["own"],row["foe"],row["sim"],row["seat"],preview="native")
        orig=s.data.read(s.prior.capture_path(i))["first"]
        for entry in orig["prefix"]:
            match.battle.step(entry["choices"])
        assert s.data.old.digest(match.obs())==orig["digest"]
        q=s.prior.Choices(row["seed"],row["own"],row["foe"],{})
        baseline=q.rank(match,match.view,s.data.batch_obs(match.obs()))
        orders=orig["actions"][0]
        restore_match=baseline[:2]==tuple(orders)
        trial=s.Decision(True,True)
        with patch.object(s.native,"NATIVE_PLAN",trial.run):
            a,b,*_=q.rank(match,match.view,s.data.batch_obs(match.obs()))
        result=dict(index=i,seed=row["seed"],op=row["op"],original_reproduced=restore_match,
                    disputed=a!=b,pair_available=a!=b and a in orders and b in orders)
        if result["pair_available"] and trial.cache is not None and len(trial.cache["first"])==4:
            initial=trial.work.copy()
            score=np.asarray(row["outcomes"]).mean(0)
            picks=[]
            for targeted in (False,True):
                trial.work=initial.copy()
                choose_neural,worlds=trial.resolve(a,b,targeted)
                chosen=orders.index(b if choose_neural else a)
                assert trial.work[0]==64
                picks.append(dict(index=chosen,score=float(score[chosen]),worlds=worlds))
            result.update(picks=picks,linear=float(score[orders.index(a)]))
        s.league.write_locked(file(i),result)
    finally:
        match.battle.close()


def main():
    training=s.data.read(s.prior.OUT/"calibration.json")
    s.study.s.old.exp.pool(decision,[r for r in training if not file(r["index"]).exists()],24)
    records=[s.data.read(file(r["index"])) for r in training]
    sample=[r for r in records if "picks" in r]
    events=Counter(r["picks"][0]["index"]!=r["picks"][1]["index"] for r in sample)
    x=np.array([[r["picks"][0]["score"]-r["linear"],r["picks"][1]["score"]-r["linear"],
                 r["picks"][1]["score"]-r["picks"][0]["score"]] for r in sample])
    rng=np.random.default_rng(903184)
    bs=x[rng.integers(len(x),size=(16000,len(x)))].mean(1)
    effects=[dict(delta=float(v),interval=np.quantile(bs[:,j],[.025,.975]).tolist()) for j,v in enumerate(x.mean(0))]
    s.league.write_locked(s.OUT/"terminal-diagnostic.json",dict(records=records,effects=effects))
    result=s.prior.critic.full.primary.ev.display
    md=["# Do the extra simulated worlds pick the better move?", "",
        f"Of {len(records)} earlier training-roster disagreements, the four-world pilot disputed a move on {sum(r['disputed'] for r in records)}. On {len(sample)} boards it nominated the same two physical orders for which four independent paired terminal outcomes were already available. The two budgets chose different winners on {events[True]} of these boards. Each search spent 64 slots.", "",
        "| One-decision comparison | Mean terminal gain, points [95%] |", "|---|---:|"]
    for j,name in enumerate(("Uniform vs linear move","Targeted vs linear move","Targeted vs uniform")):
        md.append(f"| {name} | {result(effects[j])} |")
    md+=["","Each retained board is weighted equally. Intervals resample boards. The labels use the linear policy after the single forced move. They come from the earlier training study and are accessed only for this diagnostic. A four-world pilot can choose a different pair from the archived eight-world chooser.", "",
         "[Full-game evaluation](README.md) · [Single-position results](terminal-diagnostic.json)"]
    (s.OUT/"terminal-diagnostic.md").write_text("\n".join(md)+"\n")
    print("\n".join(md[:9]),flush=True)


if __name__=="__main__":
    s.data.init()
    main()

