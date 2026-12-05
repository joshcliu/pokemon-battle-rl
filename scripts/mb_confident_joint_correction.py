"""Fit an additive or interaction correction, then test finished games on unused roster pairs."""
import argparse
import functools
from pathlib import Path
from unittest.mock import patch

import numpy as np

import mb_ppo_shortlist as games
import resume_mb_actor_pass as recovery
import train_mb_crossed_allies as value
from mb_context_credit_data import fixture


actor,data,league,inc=games.actor,games.data,games.league,games.inc
NAME="sketch5-mb-confident-joint-correction"
RUN,OUT=data.ROOT/"runs"/NAME,data.ROOT/"results"/NAME
ARMS=("incumbent","confidentadd","confidentpair")


def public_margin(scores):
    first,second=sorted(scores,reverse=True)[:2]
    return float(first-second)


def schedule(training):
    previous=data.fixture_bank()+data.old.pick_fixtures()+data.read(games.OUT/"inputs.json")["matrix"]
    used={tuple(sorted((r["own"],r["foe"]))) for r in previous}
    dev=data.read(league.v1.OUT/"development.json");reserve=data.read(league.v1.OUT/"rosters.json")
    protected=set(dev["a"]+dev["b"]+reserve["test_a"]+reserve["test_b"])|training
    protected_hash={league.v1.filehash(data.ROOT/k) for k in protected}
    target=dict(zip(league.OPPONENTS,(2,2,2,5,5),strict=True))
    cells={(s,o):[] for s in data.SEEDS for o in league.OPPONENTS}
    pairs=0
    for i in range(160000,400000,8):
        own,foe,_,op,s,_,held=fixture(i)
        pair=tuple(sorted((own,foe)))
        if not held or own==foe or pair in used or len(cells[s,op])==target[op]:continue
        assert all(k not in protected and league.v1.filehash(data.ROOT/k) not in protected_hash for k in pair)
        used.add(pair);cells[s,op].append((i,own,foe));pairs+=1
        if pairs==64:break
    assert pairs==64
    matrix=[]
    for (s,op),records in cells.items():
        assert len(records)==target[op]
        for source,a,b in records:
            index=len(matrix)//2
            for j,(own,foe) in enumerate(((a,b),(b,a))):
                matrix.append(dict(index=index,direction=j,source=source,op=op,seed=s,own=own,foe=foe,
                    seat=("p1","p2")[(index+s+j)%2],sim=1788300000+index*41+j))
    return matrix


def fit():
    bank=data.read(actor.breadth.base.source.OUT/"natural.json")["outcomes"]
    rows=[r for r in actor.breadth.collect() if not r["held"]]
    source=actor.manifest()["training_rosters"]
    threshold=float(np.median([public_margin(r["board"]["scores"]) for r in rows]))
    collected=[]
    matched=[]
    for r in rows:
        if public_margin(r["board"]["scores"])<=threshold:continue
        i,k,b=r["index"],r["key"],r["board"]
        root=actor.study.root(i)
        assert root["own"] in source and root["foe"] in source and not root["validation"]
        a,c,d,e=b["actions"]
        assert (a[0],e[1])==tuple(c) and (e[0],a[1])==tuple(d)
        y=np.array(bank[f"{i}-{k}"])
        assert y.shape==(8,4)
        collected.append(dict(index=i,op=r["op"],validation=False,board=b,outcomes=y))
        matched.append(dict(index=i,key=k,op=r["op"],own=root["own"],foe=root["foe"],lineup=root["lineup"],opp_lineup=root["opp_lineup"],
                            digest=b["digest"],turn=b["turn"],orders=b["orders"],returns=y.mean(0).tolist()))
    matrix=schedule(set(source))
    paths=[Path(__file__),Path(value.__file__),OUT/"protocol.md",actor.study.OUT/"matrix.json",actor.OUT/"inputs.json",
           actor.breadth.base.source.OUT/"natural.json",games.OUT/"inputs.json"]
    league.write_locked(OUT/"inputs.json",dict(threshold=threshold,all_boards=len(rows),training=matched,matrix=matrix,
                 hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in paths}))
    for s in data.SEEDS:
        params=value.train(collected,s)
        league.write_locked(OUT/f"weights-{s}.json",params)
    print("fit",len(collected),"of",len(rows),"positions; threshold",threshold,"test games",len(matrix),flush=True)


@functools.lru_cache(maxsize=4)
def params(s):
    return data.read(OUT/f"weights-{s}.json")


@functools.lru_cache(maxsize=1)
def inputs():
    return data.read(OUT/"inputs.json")


def policy(s,arm,own,foe,audit):
    parent=inc.policy(s,own,foe,"modalreply")
    audit.update(complete=0,eligible=0,overrides=0)
    if arm==ARMS[0]:return parent
    weights=params(s)
    def act(m,v,raw):
        def plan(*args):
            res=data.ORIGINAL_PLANNER(*args)
            if res["ids"] is None:return res
            actions=res["pairs"][res["ids"]].tolist()
            scores=np.asarray(res["values"])+res["gap"]
            options=value.study.alternatives(actions,scores,actions.index(res["action"]))
            if not options:return res
            audit["complete"]+=1
            _,ids=max(options,key=lambda p:p[0])
            prior=scores[ids]
            if public_margin(prior)<=inputs()["threshold"]:return res
            audit["eligible"]+=1
            four=[actions[i] for i in ids]
            assert four[0]==res["action"]
            orders=[league.text_choice(v,a).removeprefix("/choose ") for a in four]
            features=value.design(value.study.embedding.semantic(s,raw,four),orders,prior)
            k=value.choice(features,prior,weights,arm==ARMS[2])
            audit["overrides"]+=int(k!=0)
            return dict(res,action=four[k])
        with patch.object(league,"plan",plan):
            return parent(m,v,raw)
    return act


def game(task):
    with patch.object(games,"policy",policy),patch.object(games,"RUN",RUN):
        games.game(task)


def path(r,a):
    return RUN/"games"/a/f"{r['index']}-{r['direction']}.json"


def select(jobs):
    matrix=inputs()["matrix"]
    tasks=[(r,a) for r in matrix for a in ARMS if not path(r,a).exists()]
    rng=np.random.default_rng(79251128)
    with patch.object(actor,"init",recovery.init):
        actor.pool(game,[tasks[i] for i in rng.permutation(len(tasks))],jobs)
    rows=[]
    for r in matrix:
        records=[data.read(path(r,a)) for a in ARMS];g=records[0]
        assert all(all(x[k]==g[k] for k in (*r.keys(),"lineup","opp_lineup")) for x in records)
        rows.append(dict(**r,lineup=g["lineup"],opp_lineup=g["opp_lineup"],scores=[x["score"] for x in records],audits=[x["audit"] for x in records]))
    avg=np.zeros(3);boot=np.zeros((20000,3));by_op={}
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        groups={}
        for r in rows:
            if r["op"]==op:groups.setdefault(r["index"],[]).append(r["scores"])
        x=np.array([np.mean(z,0) for z in groups.values()]);by_op[op]=x.mean(0).tolist();avg+=w*x.mean(0)
        boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    best=1+int(avg[2]>avg[1]);paired={}
    for name,i,j in (("additive",1,0),("interaction",2,0),("interaction_minus_additive",2,1)):
        paired[name]=dict(delta=avg[i]-avg[j],interval=np.quantile(boot[:,i]-boot[:,j],[.025,.975]).tolist())
    selected=ARMS[best] if avg[best]-avg[0]>=.01 else None
    league.write_locked(OUT/"selection.json",dict(scores=dict(zip(ARMS,avg.tolist(),strict=True)),paired=paired,by_opponent=by_op,
                        selected=selected,fixtures=rows))
    print(avg,selected,flush=True)


def version(arm,s):
    files=[OUT/"inputs.json",OUT/"selection.json",OUT/f"weights-{s}.json",inc.OUT/"versions"/f"modalreply-{s}.json"]
    dest=OUT/"versions"/f"{arm}-{s}.json"
    league.write_locked(dest,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files})
    return dest


def play(t):
    arm,task=t
    if arm=="parent":return inc.ev.play(t)
    def factory(mode,s,own,foe,role,checkpoint=None):
        if role!="candidate":return data.context.ORIGINAL(mode,s,own,foe,role,checkpoint)
        return policy(s,arm,own,foe,{})
    with patch.object(league,"battle_policy",factory):league.play(task)


def report():
    assert all(int((RUN/f"{k}.status").read_text())==0 for k in ("fit","select","screen"))
    i,s,c=[data.read(OUT/f"{k}.json") for k in ("inputs","selection","verified")]
    md=["# Can a return-trained policy correct confident joint moves?", "",
        f"The correction trained on {len(i['training'])} of {i['all_boards']} fitting boards. Each had four legal combinations with eight matched terminal outcomes each. The trained policy could intervene when the search score favored the best measured pair over the next by more than {i['threshold']:.4f}. Both models used the same frozen transformer embeddings, data and search. The second model additionally learned a partner interaction.", "",
        "Each model played the same 128 full games on 64 new roster pairings in both directions. All five opponents, native fours and four checkpoint seeds were matched.", "",
        "| Full-game policy | Weighted score | Change vs incumbent, points [paired 95%] | Overrides / eligible decisions |","|---|---:|---:|---:|"]
    for j,(a,t) in enumerate(zip(ARMS,("Incumbent","Shared individual values","Shared values and partner interaction"),strict=True)):
        d=s["paired"].get(("","additive","interaction")[j])
        effect="Reference" if d is None else f"{100*d['delta']:+.2f} [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}]"
        counts=[sum(r["audits"][j][k] for r in s["fixtures"]) for k in ("overrides","eligible")]
        md.append(f"| {t} | {s['scores'][a]:.2%} | {effect} | {str(counts[0])+' / '+str(counts[1]) if j else '—'} |")
    d=s["paired"]["interaction_minus_additive"]
    md+=["",f"The partner interaction changed the full-game score by {100*d['delta']:+.2f} points relative to the additive correction, with a paired interval from {100*d['interval'][0]:+.2f} to {100*d['interval'][1]:+.2f}."]
    if c["screen"]:
        md+=["",f"The selected correction scored {c['screen']['weighted_score']:.2%} on the frozen 640-game league."]
    else:
        md+=["","Neither correction gained a full point over the incumbent for league promotion."]
    if c["confirmation"]:
        md+=["",f"The independent 1,280-game confirmation scored {c['confirmation']['weighted_score']:.2%}."]
    md+=["","[Protocol](protocol.md) · [Training boards, exact teams and fresh evaluation matrix](inputs.json) · [Per-opponent scores, fours and all outcomes](selection.json) · [Verified result](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("fit","select","screen","report"));p.add_argument("--jobs",type=int,default=28);args=p.parse_args()
    data.init()
    if args.stage=="fit":fit()
    elif args.stage=="select":select(args.jobs)
    elif args.stage=="report":report()
    else:
        with patch.object(games.gate,"OUT",OUT),patch.object(games.gate,"ARM",data.read(OUT/"selection.json")["selected"]),patch.object(games.gate,"version",version),patch.object(games.gate,"play",play):
            games.gate.screen(args.jobs)

