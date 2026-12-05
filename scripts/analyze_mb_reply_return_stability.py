"""Check whether a win gained on one draw survives an independent draw on the same board."""
import numpy as np
import mb_reply_conditioned_returns as study

data,league=study.data,study.league


def summarize(rows,rng):
    w=data.read(league.OUT/"weights.json")["weights"]
    mean=np.zeros(5);bs=np.zeros((24000,5))
    for op,weight in w.items():
        group=[r for r in rows if r["op"]==op]
        x=np.array([r["v"] for r in group]);assert len(x)
        mean+=weight*x.mean(0);bs+=weight*x[rng.integers(len(x),size=(len(bs),len(x)))].mean(1)
    return [dict(mean=float(m),interval=np.quantile(bs[:,i],[.025,.975]).tolist()) for i,m in enumerate(mean)]


def main():
    boards=data.read(study.OUT/"boards.json")["rows"]
    samples={r["index"]:r["draws"] for r in data.read(study.OUT/"returns.json")["rows"]}
    weights=data.read(league.OUT/"weights.json")["weights"]
    cut={op:float(np.median([r["forecast_gain"] for r in boards if r["op"]==op and not r["validation"]])) for op in weights}
    cols=("natural","observed","one_draw_selection","discriminating_draw","opposite_signed_draws")
    stats={};rows=[]
    for r in boards:
        d=samples[r["index"]]
        natural=np.array([e["scores"]["natural"][1]-e["scores"]["natural"][0] for e in d])
        observed=np.array([e["scores"]["observed"][1]-e["scores"]["observed"][0] for e in d])
        cross=np.mean([float(natural[i]>0)*natural[1-i] for i in range(2)])
        rows.append(dict(index=r["index"],op=r["op"],held=r["validation"],high=r["forecast_gain"]>=cut[r["op"]],
                         v=[natural.mean(),observed.mean(),cross,(natural!=0).mean(),float(natural.prod()<0)]))
    rng=np.random.default_rng(510022)
    for held,setname in ((False,"fitting"),(True,"held")):
        for groupname,selector in (("all",lambda r:True),("smaller",lambda r:not r["high"]),("larger",lambda r:r["high"])):
            group=[r for r in rows if r["held"]==held and selector(r)]
            if set(r["op"] for r in group)!=set(weights):
                stats[setname+"_"+groupname]=dict(boards=len(group),metrics=None)
            else:
                stats[setname+"_"+groupname]=dict(boards=len(group),metrics=dict(zip(cols,summarize(group,rng),strict=True)))
    league.write_locked(study.OUT/"return-reliability.json",dict(cutoffs=cut,groups=stats))
    md=["# Can an apparent allied improvement repeat on an independent draw?","",
        "Within each board a draw compares both allied orders with matched randomness. To score a one-draw update, select the alternative only if it beats the original on draw one, evaluate it on draw two, and reverse the roles. The candidate alternative was originally suggested by the informed planner. The fresh-draw comparison uses natural opposing replies.","",
        "| Boards | Count | Always take alternative, points [95%] | Select on one draw and evaluate on the other, points [95%] | Fraction of draws separating the actions |",
        "|---|---:|---:|---:|---:|"]
    def show(d):
        lo,hi=d["interval"];return f"{100*d['mean']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
    for k,title in (("fitting_all","Fitting"),("held_all","Held-out"),("held_smaller","Held-out, smaller informed forecast gain"),("held_larger","Held-out, larger informed forecast gain")):
        g=stats[k];m=g["metrics"]
        if m:md.append(f"| {title} | {g['boards']} | {show(m['natural'])} | {show(m['one_draw_selection'])} | {m['discriminating_draw']['mean']:.2%} |")
        else:md.append(f"| {title} | {g['boards']} | Missing at least one opponent | — | — |")
    md+=["","The forecast-gain cutoffs are the fitting-board median within each opponent. Intervals resample complete boards within opponent. Both held-out subsets are small. [Exact paired draws](returns.json) · [Full-game evaluation](README.md)"]
    (study.OUT/"return-reliability.md").write_text("\n".join(md)+"\n")


if __name__=="__main__":main()

