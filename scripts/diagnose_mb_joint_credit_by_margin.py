"""Measure held-out partner credit where the incumbent is more or less certain."""
import itertools

import numpy as np

import diagnose_mb_ppo_partner_credit as credit

study=credit.study


def measure(board, returns):
    order=credit.curves.crossed_indices(board["actions"])
    assert order is not None and board["actions"][0]==board["original"]
    score=np.asarray(board["scores"],float)[order].reshape(2,2)
    ys=np.asarray(returns)[:,order].reshape(8,2,2)
    original=order.index(0)
    assert np.isclose(score.flat[original],score.max())
    effects=[]
    for select in itertools.combinations(range(8),4):
        test=[i for i in range(8) if i not in select]
        tr=ys[list(select)].mean(0)
        label=ys[test].mean(0)
        # Stable tie preference for the incumbent, then its remaining scores.
        priority=score.copy()
        priority.flat[original]+=1e-10
        full=credit.best(tr,priority)
        additive=credit.best(tr.mean(0)[None,:]+tr.mean(1)[:,None],priority)
        effects.append([label.flat[full]-label.flat[original],label.flat[additive]-label.flat[original],
                        label.flat[full]-label.flat[additive],float(full!=additive)])
    return np.mean(effects,0).tolist()


def main():
    rows=study.breadth.collect()
    bank=study.data.read(study.breadth.base.source.OUT/"natural.json")["outcomes"]
    def gap(r):
        scores=sorted(r["board"]["scores"],reverse=True)
        return scores[0]-scores[1]
    threshold=float(np.median([gap(r) for r in rows if not r["held"]]))
    held=[]
    for r in rows:
        if not r["held"]:continue
        z=measure(r["board"],bank[f"{r['index']}-{r['key']}"])
        fixture=study.study.root(r["index"])
        held.append(dict(index=r["index"],key=r["key"],seed=r["seed"],op=r["op"],own=fixture["own"],foe=fixture["foe"],
                    gap=gap(r),v=z,orders=r["board"]["orders"]))
    labels=["joint_minus_incumbent","additive_minus_incumbent","joint_minus_additive","fraction_changed"]
    result={}
    for label,use in (("close",lambda d:d<=threshold),("clear",lambda d:d>threshold)):
        subset=[r for r in held if use(r["gap"])]
        assert set(r["op"] for r in subset)==set(study.league.OPPONENTS[-2:])
        stats=dict(zip(labels,study.breadth.payoff.paired(subset),strict=True))
        result[label]=dict(positions=len(subset),fixtures=len({r["index"] for r in subset}),stats=stats)
    study.league.write_locked(study.OUT/"margin-credit.json",dict(threshold=threshold,groups=result,fixtures=held))
    md=["# Where is there evidence for coordinated move selection?", "",
        f"The median gap between the incumbent's two highest scores among the four measured commands on fitting boards was {threshold:.4f}. We applied that public threshold to the 64 held-out positions. On each position we fitted the joint and additive move values from four matched terminal draws and scored both choices on the other four, over all 70 splits. The incumbent supplied later turns.", "",
        "| Incumbent margin | Positions | Joint minus incumbent, points | Additive minus incumbent, points | Joint minus additive, points [paired 95%] |",
        "|---|---:|---:|---:|---:|"]
    for key,row in result.items():
        stats=row["stats"]
        j=stats["joint_minus_additive"]
        md.append(f"| {key} | {row['positions']} | {100*stats['joint_minus_incumbent']['mean']:+.2f} | {100*stats['additive_minus_incumbent']['mean']:+.2f} | {100*j['mean']:+.2f} [{100*j['interval'][0]:+.2f}, {100*j['interval'][1]:+.2f}] |")
    md+=["","Choosing an action with trial outcomes is available during simulator training. These branch estimates measure the value of collecting such feedback at a known board. A deployed actor must predict that choice on new boards from public information. Intervals resample fixtures within opponent and condition on the eight draws.", "",
         "[Per-position public margins, move orders and paired estimates](margin-credit.json) · [Full-game results](README.md)"]
    (study.OUT/"margin-credit.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":
    main()

