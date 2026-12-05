"""Compare equal-cost branch allocations against independent held-out outcomes."""
import gzip
import pickle
import numpy as np
import mb_reliable_pair_credit as study

def choose(scores,eligible):
    return min(eligible,key=lambda j:(-scores[j],j))

def main():
    names=("parent","uniform2","uniform3","halving12","uniform6","uniform12")
    rows=[]
    for i in range(study.GAMES):
        with gzip.open(study.path(i),"rb") as f:g=pickle.load(f)
        for r in g["rows"]:
            if len(r["actions"])!=4:continue
            y=(r["outcomes"][:,:,0]+1)/2
            if not np.isfinite(y).all():continue
            first=y[:2].mean(0);rank=sorted(range(4),key=lambda j:(-first[j],j))
            picks=[0,rank[0],choose(y[:3].mean(0),range(4)),choose(y[:4].mean(0),rank[:2]),
                   choose(y[:6].mean(0),range(4)),choose(y[:12].mean(0),range(4))]
            held=y[12:].mean(0)
            rows.append(dict(fixture=i,seed=g["seed"],turn=r["turn"],opponent=g["op"],
                        picks=picks,held_scores=held.tolist(),regret=(held.max()-held[picks]).tolist()))
    ids=sorted({r["fixture"] for r in rows})
    totals=np.array([[sum(r["held_scores"][r["picks"][j]] for r in rows if r["fixture"]==i)
                    for j in range(len(names))] for i in ids])
    n=np.array([sum(r["fixture"]==i for r in rows) for i in ids])
    rng=np.random.default_rng(69203)
    weights=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=10000)
    boot=(weights@totals)/(weights@n)[:,None]
    def compare(j,k):
        diff=float((totals[:,j]-totals[:,k]).sum()/n.sum())
        ci=np.quantile(boot[:,j]-boot[:,k],[.025,.975]).tolist()
        return dict(delta=diff,fixture_bootstrap_95=ci)
    result=dict(complete_positions=len(rows),games=len(ids),score={name:float(totals[:,j].sum()/n.sum()) for j,name in enumerate(names)},
                vs_parent={name:compare(j,0) for j,name in enumerate(names)},equal_cost_halving_minus_uniform=compare(3,2),rows=rows)
    study.league.v1.save(study.OUT/"allocation.json",result)
    print(len(rows),result["vs_parent"],result["equal_cost_halving_minus_uniform"],flush=True)

if __name__=="__main__":main()

