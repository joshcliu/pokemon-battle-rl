"""Locate forecast errors on influential turns using only public confidence for triage."""
from pathlib import Path
import numpy as np
import torch

import train_mb_decision_weighted_replies as fit

study,data,league,response=fit.study,fit.data,fit.league,fit.response


def move_family(token):
    if token<7:return token
    return 7+(token-7)//5


@torch.no_grad()
def one(seed):
    bank=fit.prev.bank()
    selected,_=fit.flags(bank)
    scores=[]
    for g in data.read(fit.prev.SOURCE/"data.json")["fixtures"]:
        row=data.load_gzip(study.path(g,g["rep"]))
        for p in row["rows"]:
            if "base" in p:
                ranked=np.sort(p["base"])
                scores.append(float(ranked[-1]-ranked[-2]))
            else:scores.append(float("inf"))
    assert len(scores)==len(selected)
    tagged=[]
    for arm,net in ((study.games.ARM,fit.prev.Frozen(study.inc.ev.gate.fitted(seed))),(study.FOCUS,fit.prev.Frozen(fit.model(study.FOCUS,seed)))):
        rows=[]
        for ids in torch.arange(len(selected)).split(32):
            z,_=net(bank["x"][ids],bank["prior"][ids])
            ps=response.dense_probs(z,bank["ids"][ids]).flatten(1)
            vals,codes=ps.topk(5)
            for i,index in enumerate(ids.tolist()):
                truth=bank["y"][index].tolist()
                supported=bool(bank["support"][index])
                target=47*truth[0]+truth[1] if min(truth)>=0 else -1
                best=int(codes[i,0]);guessed=[best//47,best%47]
                same=[a==b and b>=0 for a,b in zip(guessed,truth,strict=True)]
                joint=all(same)
                family=all(b>=0 and move_family(a)==move_family(b) for a,b in zip(guessed,truth,strict=True))
                candidates=[int(c) for c,p in zip(codes[i],vals[i],strict=True) if float(p)>0]
                rows.append(dict(index=index,op=int(bank["op"][index]),held=bool(bank["held"][index]),marked=bool(selected[index]),
                         supported=supported,exact=joint,top3=target in candidates[:3],top5=target in candidates,
                         one=sum(same)==1,neither=not any(same),only_targets=family and not joint,
                         public_margin=scores[index],confidence=float(vals[i,0])))
        weights=data.read(league.OUT/"weights.json")["weights"]
        partitions={}
        for name in ("all","marked","other"):
            cells={}
            for oi,op in enumerate(league.OPPONENTS):
                group=[r for r in rows if r["op"]==oi and r["held"] and (name=="all" or r["marked"]==(name=="marked"))]
                cells[op]={k:float(np.mean([r[k] for r in group])) for k in ("supported","exact","top3","top5","one","neither","only_targets")}
            partitions[name]={k:sum(w*cells[op][k] for op,w in weights.items()) for k in next(iter(cells.values()))}
        triage={}
        for name in ("public_margin","confidence"):
            by={}
            for oi,op in enumerate(league.OPPONENTS):
                train=[r[name] for r in rows if r["op"]==oi and not r["held"]]
                cut=float(np.quantile(train,.25))
                test=[r for r in rows if r["op"]==oi and r["held"]]
                picked=[r for r in test if r[name]<=cut]
                hits=sum(r["marked"] for r in picked)
                by[op]=dict(flagged=len(picked)/len(test),precision=hits/len(picked) if picked else 0,
                            recall=hits/sum(r["marked"] for r in test))
            triage[name]={k:sum(w*by[op][k] for op,w in weights.items()) for k in ("flagged","precision","recall")}
        tagged.append(dict(arm=arm,partitions=partitions,triage=triage))
    league.write_locked(study.OUT/f"sensitive-errors-{seed}.json",tagged)


def main():
    data.init()
    study.exp.pool(one,list(data.SEEDS),4)
    records=[data.read(study.OUT/f"sensitive-errors-{s}.json") for s in data.SEEDS]
    def avg(i,group,part,k):return float(np.mean([r[i][group][part][k] for r in records]))
    md=["# Which opposing orders are hard to forecast?","",
        "A sensitive turn is one where giving the planner the recorded opposing order changed its allied move. The 188 sensitive turns are drawn from the same 996 roster-disjoint validation decisions. The metric weights the five opponents as in the league and averages four checkpoints.","",
        "| Public predictor on sensitive turns | True pair supported | Exact top one | True pair in top three | True pair in top five | Exactly one command right | Neither right | Both move identities right, only targeting wrong |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for i,title in enumerate(("Frozen six-order forecast","Decision-weighted forecast")):
        vals=[avg(i,"partitions","marked",k) for k in ("supported","exact","top3","top5","one","neither","only_targets")]
        md.append("| "+title+" | "+" | ".join(f"{v:.2%}" for v in vals)+" |")
    md+=["","For a move, identity includes the move slot and Mega choice. For a switch it includes the Pokémon. Top-three and top-five count only legal commands with positive probability.","",
        "| Public signal on all held turns | Fraction flagged | Sensitive among flagged | Fraction of all sensitive turns found |","|---|---:|---:|---:|"]
    for k,title in (("public_margin","Small value margin between the best two allied commands"),("confidence","Low probability of the most likely opposing pair")):
        vals=[avg(0,"triage",k,key) for key in ("flagged","precision","recall")]
        md.append("| "+title+" | "+" | ".join(f"{v:.2%}" for v in vals)+" |")
    md+=["","Each cutoff is the fitting-set lower quartile within opponent. These are descriptive stratified results. A deployed triage rule would need to use one public cutoff or infer the opponent type. [Full-game comparison](README.md)"]
    (study.OUT/"error-analysis.md").write_text("\n".join(md)+"\n")


if __name__=="__main__":main()

