"""Separate repeatable same-board action advantages from transfer to a different matchup."""
import itertools
from pathlib import Path

import numpy as np

import train_mb_mixed_rollin as train

study, data, league = train.study, train.data, train.league


def outcome(board, row, route):
    values = []
    for draw in range(study.DRAWS):
        b = data.read(study.end_path(row["index"], row["rep"], route, draw))
        assert b["digest"] == board["digest"] and b["orders"] == board["orders"]
        values.append(b["scores"])
    y = np.asarray(values)
    assert y.shape == (4,4)
    return y


def retrial(y):
    observed, fresh, changed = [], [], []
    for first in itertools.combinations(range(4), 2):
        second = [d for d in range(4) if d not in first]
        fit, test = y[list(first)].mean(0), y[second].mean(0)
        k = int(fit.argmax())
        observed.append(fit[k] - fit[0])
        fresh.append(test[k] - test[0])
        changed.append(k != 0)
    return list(map(float,(np.mean(observed),np.mean(fresh),np.mean(changed))))


def interval(rows, weights):
    mean = np.zeros(5)
    boot = np.zeros((20000,5))
    rng = np.random.default_rng(6924318)
    for op, w in weights.items():
        bucket = {}
        for r in rows:
            if r["op"] == op:
                bucket.setdefault(r["index"],[]).append(r["metrics"])
        x = np.array([np.mean(v,0) for v in bucket.values()])
        mean += w*x.mean(0)
        boot += w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    keys = ("same_draw_selection", "new_draw_return", "fraction_changed_by_draws",
            "new_fixture_critic_return", "fraction_changed_by_critic")
    return {k:dict(mean=float(mean[j]),paired_95=np.quantile(boot[:,j],[.025,.975]).tolist())
            for j,k in enumerate(keys)}


def main():
    assert int((study.RUN/"endings.status").read_text())==0
    slots=data.read(study.OUT/"matrix.json")["slots"]
    weights=data.read(league.OUT/"weights.json")["weights"]
    fold={};rng=np.random.default_rng(758241)
    for op in league.OPPONENTS:
        ids=sorted({r["index"] for r in slots if r["op"]==op})
        fold.update({int(i):j%4 for j,i in enumerate(rng.permutation(ids))})
    result={}
    for arm in train.ARMS:
        rows=[]
        for s in data.SEEDS:
            groups=train.dataset(slots,arm,s)
            for held in range(4):
                sub={op:{i:v for i,v in group.items() if fold[i]!=held} for op,group in groups.items()}
                model=train.fit_one(sub,s)
                for r in slots:
                    if fold[r["index"]]!=held or r["seed"]!=s:continue
                    route="incumbent" if arm==train.ARMS[0] else r["actual"]
                    b=study.root(r["index"],r["rep"])["boards"][route]
                    x=train.design(b,s);score=np.asarray(b["scores"])
                    change=(x@np.asarray(model["ensemble"]).T).clip(-model["bound"],model["bound"])
                    gain=(change+score[:,None]-score[0]).min(1)
                    k=int(gain.argmax()) if gain.max()>1.e-9 else 0
                    y=outcome(b,r,route)
                    metrics=[*retrial(y),float((y[:,k]-y[:,0]).mean()),float(k!=0)]
                    rows.append(dict(index=r["index"],rep=r["rep"],op=r["op"],seed=s,fold=held,route=route,
                                     turn=b["turn"],orders=b["orders"],pick=k,terminal_scores=y.tolist(),metrics=metrics))
        assert len(rows)==len(slots)
        result[arm]=dict(summary=interval(rows,weights),changed=sum(bool(r["pick"]) for r in rows),rows=rows)
    league.write_locked(study.OUT/"transfer.json",dict(folds=4,results=result,
        files={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in (Path(__file__),study.OUT/"fit-inputs.json")}))
    md=["# Can the training signal survive fresh battles?","",
        "Each position has four legal allied orders and four terminal draws per order. First we chose the winningest order on two draws and evaluated it on the other two. We averaged all six ways to split the four draws, breaking ties in favor of the incumbent or the earliest tied alternative. Then we fitted the deployment critic with one quarter of matchup pairs withheld and tested its choice on all four draws of the withheld pairs. All repetitions for a matchup stayed in one fold. A Pokémon roster could recur in another fitting matchup.",
        "","| Position collection | Apparent gain on selection draws | Gain on fresh draws [95%] | Critic gain on withheld matchups [95%] | Critic overrides |",
        "|---|---:|---:|---:|---:|"]
    for arm,name in zip(train.ARMS,train.NAMES,strict=True):
        v=result[arm];s=v["summary"]
        def effect(k):
            m=s[k];lo,hi=m["paired_95"]
            return f"{100*m['mean']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
        md.append(f"| {name} | {100*s['same_draw_selection']['mean']:+.2f} | {effect('new_draw_return')} | {effect('new_fixture_critic_return')} | {v['changed']}/{len(slots)} |")
    md+=["","Values are percentage-point changes in terminal branch win score relative to keeping the incumbent’s order. Intervals resample whole matchup pairs within each opposing policy with league weights. These positions are drawn from the fitting roster pool. The frozen full-game league evaluates the deployed policy separately.",
         "","[Position-level predictions, draws and folds](transfer.json) · [Full-game study](README.md)"]
    (study.OUT/"transfer.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":
    main()

