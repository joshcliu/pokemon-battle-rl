"""Compare board coverage and repeated natural returns at the same terminal-game budget."""
import argparse
import functools
import hashlib
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import train_mb_natural_payoffs as base
import train_mb_joint_payoff as payoff
import mb_partner_proposals as evaluation

data,league,study = base.data,base.league,base.study
NAME = "sketch5-mb-natural-breadth"
RUN,OUT = data.ROOT/"runs"/NAME, data.ROOT/"results"/NAME
SCOPE = SimpleNamespace(RUN=RUN, OUT=OUT, cross=study.cross, pool=study.pool)
ARMS = ("naturalwide","naturaldeep")
TITLES = ("Wider board coverage, two draws", "Repeated returns, eight draws")


def rank(*fields):
    return hashlib.sha256("|".join(map(str,fields)).encode()).digest()


def collect():
    rows=[]
    for r in data.read(study.OUT/"matrix.json"):
        for k,b in study.root(r["index"])["boards"].items():
            rows.append(dict(index=r["index"],key=k,op=r["op"],seed=r["seed"],held=r["validation"],board=b))
    return rows


def choose(rows,seed):
    by_op = defaultdict(lambda:defaultdict(list))
    for r in rows:
        if not r["held"]:
            by_op[r["op"]][r["index"]].append(r)
    wide,deep=[],[]
    for op,matches in sorted(by_op.items()):
        ordered=[]
        for idx in sorted(matches,key=lambda i:rank("match",seed,op,i)):
            ordered.append(sorted(matches[idx],key=lambda r:rank("board",seed,idx,r["key"])))
        spread=[r for layer in zip_longest(*ordered) for r in layer if r is not None]
        n=len(spread)//4
        wide.extend(spread[:4*n])
        deep.extend(spread[:n])
    return (wide,deep)


def lock():
    rows=collect()
    refs=[Path(__file__),OUT/"protocol.md",Path(base.__file__),base.source.OUT/"natural.json",study.OUT/"matrix.json"]
    manifest={}
    for seed in data.SEEDS:
        arms={}
        for arm,examples in zip(ARMS,choose(rows,seed),strict=True):
            arms[arm]=[]
            for r in examples:
                i,k=r["index"],r["key"]
                draws=list(range(8))
                if arm==ARMS[0]:
                    draws=sorted(sorted(draws,key=lambda d:rank("draw",seed,i,k,d))[:2])
                arms[arm].append(dict(index=i,key=k,op=r["op"],draws=draws))
        a,b=([ (r["index"],r["key"]) for r in arms[k] ] for k in ARMS)
        assert len(set(a))==len(a)==4*len(b) and set(b)<=set(a)
        assert all(sum(len(r["draws"]) for r in arms[k])==len(a)*2 for k in ARMS)
        manifest[str(seed)]=arms
    league.write_locked(OUT/"inputs.json",dict(training=manifest,files={
        str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs}))
    print("positions",len(a),len(b),"terminal outcomes per arm per seed",len(a)*8,flush=True)


def fit():
    manifest=data.read(OUT/"inputs.json")["training"]
    bank=data.read(base.source.OUT/"natural.json")["outcomes"]
    rows=collect()
    by_id={(r["index"],r["key"]):r for r in rows}
    fitted={}
    for s in data.SEEDS:
        for arm in ARMS:
            taken=manifest[str(s)][arm]
            examples=[by_id[r["index"],r["key"]] for r in taken]
            assert all(not r["held"] for r in examples)
            labels={}
            for r in taken:
                key=f"{r['index']}-{r['key']}"
                labels[key]=np.asarray(bank[key])[r["draws"]]
            fitted[s,arm]=base.fit_one(examples,labels,s,False)
            league.write_locked(OUT/f"{arm}-{s}.json",fitted[s,arm])
    test=[]
    for r in rows:
        if not r["held"]:continue
        s,b=r["seed"],r["board"]
        scores=np.mean(bank[f"{r['index']}-{r['key']}"],axis=0)
        design=payoff.design(b,s)
        k=[base.pick(b,design,fitted[s,a]) for a in ARMS]
        test.append(dict(index=r["index"],key=r["key"],op=r["op"],seed=s,choices=k,
                         v=[scores[k[0]]-scores[0],scores[k[1]]-scores[0],scores[k[0]]-scores[k[1]]]))
    metrics=dict(zip(("wide","deep","wide_minus_deep"),payoff.paired(test),strict=True))
    league.write_locked(OUT/"branches.json",dict(held=test,metrics=metrics))
    print(metrics,flush=True)


@functools.lru_cache(maxsize=8)
def model(arm,s):
    return data.read(OUT/f"{arm}-{s}.json")


def policy(arm,s,own,foe,audit=None):
    with patch.object(base,"model",model):
        return base.policy(arm,s,own,foe,audit)


def trial(t):
    with patch.object(payoff,"study",SCOPE),patch.object(payoff,"ARMS",ARMS),patch.object(payoff,"policy",policy):
        payoff.trial(t)


def select(jobs):
    with patch.object(payoff,"study",SCOPE),patch.object(payoff,"ARMS",ARMS),patch.object(payoff,"trial",trial):
        payoff.select(jobs)


def version(arm,s):
    refs=[OUT/"inputs.json",OUT/"selection.json",OUT/f"{arm}-{s}.json",
          study.cross.incumbent.OUT/"versions"/f"modalreply-{s}.json"]
    dest=OUT/"versions"/f"{arm}-{s}.json"
    league.write_locked(dest,{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    return dest


def play(t):
    with patch.object(payoff,"study",SCOPE),patch.object(payoff,"policy",policy):
        payoff.play(t)


def report():
    assert all(int((RUN/f"{k}.status").read_text())==0 for k in ("lock","fit","select","screen"))
    record=data.read(OUT/"inputs.json")["training"]
    b,s,v=[data.read(OUT/f"{key}.json") for key in ("branches","selection","verified")]
    n=[len(record[str(data.SEEDS[0])][a]) for a in ARMS]
    assert all([len(record[str(seed)][a]) for a in ARMS]==n for seed in data.SEEDS)
    md=["# Board coverage versus repeat simulations for learning joint moves","",
        f"Each arm used {n[0]*8:,} natural terminal outcomes per checkpoint seed and trained the same critic. The wide schedule used {n[0]} positions and two continuations per command. The deep schedule used a nested {n[1]} positions and eight continuations per command. Each position had four joint allied commands. The forecast, frozen transformer and search budget were identical.","",
        "| Training | Weighted score on 128 full games | Change from incumbent, points [paired 95%] |",
        "|---|---:|---:|",f"| Incumbent | {s['scores']['incumbent']:.2%} | Reference |"]
    for a,t,k in zip(ARMS,TITLES,("average","conditional"),strict=True):
        d=s["paired"][k];md.append(f"| {t} | {s['scores'][a]:.2%} | {100*d['delta']:+.2f} [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}] |")
    d=s["paired"]["conditional_minus_average"]
    z=b["metrics"]["wide_minus_deep"]
    md+=["",f"Wider coverage minus repeated draws changed full-game score by {-100*d['delta']:+.2f} points [{-100*d['interval'][1]:+.2f}, {-100*d['interval'][0]:+.2f}]. On the {len(b['held'])} unseen positions, its paired terminal effect was {100*z['mean']:+.2f} points [{100*z['interval'][0]:+.2f}, {100*z['interval'][1]:+.2f}]."]
    if v["screen"]:
        md+=["",f"The promoted policy scored {v['screen']['weighted_score']:.2%} on the frozen 640-game league."]
    else:
        md+=["","Neither arm gained the point required for promotion to the frozen league."]
    if v["confirmation"]:
        md+=["",f"The independent 1,280-game confirmation scored {v['confirmation']['weighted_score']:.2%}."]
    md+=["","[Protocol](protocol.md) · [Every selected position and draw by seed](inputs.json) · [Training rosters, fours and moves](../sketch5-mb-joint-payoff/matrix.json) · [Full-game assignments, fours and results](selection.json) · [Frozen league fixtures](../sketch5-mb-contextual-reply-learning/team-matrices.json) · [League verification](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("lock","fit","select","screen","report"))
    ap.add_argument("--jobs",type=int,default=28)
    args=ap.parse_args();data.init()
    if args.stage=="lock":lock()
    elif args.stage=="fit":fit()
    elif args.stage=="select":select(args.jobs)
    elif args.stage=="report":report()
    else:
        arm=data.read(OUT/"selection.json")["selected"]
        with patch.object(evaluation,"OUT",OUT),patch.object(evaluation,"ARM",arm),patch.object(evaluation,"play",play),patch.object(evaluation,"version",version):
            evaluation.screen(args.jobs)

