"""Fit matched critics with and without the realized opponent response as a training input."""
import argparse
import functools
import itertools
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from poke_env.battle import Move
from poke_env.data import to_id_str

import mb_joint_payoff as study
import mb_partner_proposals as evaluation
import train_mb_mixed_rollin as original

data,league=study.data,study.league
ARMS=("payoffaverage","payoffconditional")
NAMES=("Opponent-averaged critic","Reply-conditioned critic")
RIDGE=.85
BOUND=.12
GUARD=study.mixed.challenger.value.GUARD
REDIRECT={"followme","ragepowder","allyswitch"}
SPEED={"tailwind","trickroom","icywind","electroweb","bulldoze"}
SUPPORT=study.mixed.challenger.value.SUPPORT


@functools.lru_cache(maxsize=4096)
def move_features(part):
    words=part.strip().lower().split()
    name=to_id_str(words[1]) if len(words)>1 else ""
    switched=words[0]=="switch";is_move=words[0]=="move"
    move=Move(name,gen=9) if is_move else None
    target=next((int(w) for w in words[2:] if w in ("1","2","-1","-2")),0)
    attack=bool(move and move.category.name!="STATUS")
    spread=bool(move and to_id_str(str(getattr(move.target,"name",move.target))) in ("alladjacent","alladjacentfoes","allfoes"))
    flags=np.array([attack,name in GUARD,name in REDIRECT,name=="fakeout",name in SPEED,
        name in SUPPORT,switched,spread,float(move.priority)/5 if move else 0.,min(2.,move.base_power/100) if move else 0.],float)
    return flags,target


def tactical(our_order,their_order):
    ours=[move_features(p) for p in our_order.split(",")]
    theirs=[move_features(p) for p in their_order.split(",")]
    joint=np.zeros((10,11))
    for i,(flags,target) in enumerate(ours):
        directed=[f for f,t in theirs if t==i+1 or f[7]]
        away=[f for f,t in theirs if t==2-i or f[7]]
        own_target=theirs[target-1][0] if target in (1,2) else np.zeros(10)
        ctx=np.array([sum(f[0] for f in directed),sum(f[0] for f in away),sum(f[3] for f in directed),
                      sum(f[9] for f in directed),sum(f[7] for f,_ in theirs),own_target[1],own_target[6],
                      sum(f[2] for f,_ in theirs),sum(f[4] for f,_ in theirs),
                      sum(f[5] for f,_ in theirs),sum(f[6] for f,_ in theirs)])
        joint+=np.outer(flags,ctx)
    return joint.ravel()


def design(board,seed):
    general=original.design(board,seed)
    rows=[]
    for reply in board["replies"]:
        x=np.stack([tactical(order,reply) for order in board["orders"]])
        rows.append(np.column_stack((general,x-x[0])))
    z=np.stack(rows);assert np.isfinite(z).all()
    return z


def records():
    rows=[]
    for fixture in data.read(study.OUT/"matrix.json"):
        r=study.root(fixture["index"])
        for key,b in r["boards"].items():
            returns=np.empty((study.DRAWS,2,4))
            for d,j in itertools.product(range(study.DRAWS),range(2)):
                g=data.read(study.endpath(r["index"],key,d,j))
                assert (g["index"],g["key"],g["draw"],g["reply"],g["cmd"],g["orders"],g["digest"])==(
                    r["index"],key,d,j,b["executable"][j],b["orders"],b["digest"])
                returns[d,j]=g["scores"]
            assert np.isin(returns,[0,.5,1]).all()
            rows.append(dict(index=r["index"],key=key,op=r["op"],seed=r["seed"],held=r["validation"],board=b,y=returns))
    return rows


def normalized(b):
    mass=np.asarray(b["mass"]);return mass/mass.sum()


def inputs(arm,x,p):
    if arm==ARMS[0]:return np.broadcast_to(np.einsum("r,rad->ad",p,x),x.shape)
    return x


def fit_one(rows,seed,arm):
    rng=np.random.default_rng(79295135+seed);groups={}
    for r in rows:
        if r["held"]:continue
        b=r["board"];p=normalized(b);y=r["y"].mean(0)
        z=inputs(arm,design(b,seed),p)
        base=np.asarray(b["scores"])-b["scores"][0]
        target=(y-y[:,:1])-base
        groups.setdefault(r["op"],{}).setdefault(r["index"],[]).append((z[:,1:].reshape(6,-1),target[:,1:].ravel(),np.repeat(p/3,3)))
    ensemble=[]
    for _ in range(4):
        features=[];outcomes=[];weights=[]
        for op,by_match in sorted(groups.items()):
            ids=sorted(by_match)
            for idx in rng.choice(ids,len(ids),replace=True):
                examples=by_match[idx]
                for z,y,w in examples:
                    features.append(z);outcomes.append(y);weights.append(w/(len(groups)*len(ids)*len(examples)))
        x=np.vstack(features);y=np.concatenate(outcomes);w=np.concatenate(weights)
        assert np.isclose(w.sum(),1)
        scale=np.sqrt(w@(x*x)).clip(.04)
        z=x/scale
        coef=np.linalg.solve((z.T*w)@z+RIDGE*np.eye(z.shape[1]), z.T@(w*y))
        ensemble.append((coef/scale).tolist())
    return dict(seed=seed,arm=arm,coef=ensemble,bound=BOUND,ridge=RIDGE)


def pick(b,x,model):
    p=normalized(b);z=inputs(model["arm"],x,p)
    changes=(z@np.asarray(model["coef"]).T).clip(-model["bound"],model["bound"])
    gain=np.asarray(b["scores"])-b["scores"][0]
    estimate=gain[:,None]+np.sum(b["mass"])*np.einsum("r,rae->ae",p,changes)
    lower=estimate.min(1);k=int(lower.argmax())
    return k if lower[k]>1e-8 else 0


def paired(rows):
    rng=np.random.default_rng(79254418);boot=None;mean=None
    for op in league.OPPONENTS[-2:]:
        groups={}
        for r in rows:
            if r["op"]==op:groups.setdefault(r["index"],[]).append(r["v"])
        x=np.array([np.mean(v,0) for v in groups.values()]);stat=x.mean(0)/2
        samples=x[rng.integers(len(x),size=(20000,len(x)))].mean(1)/2
        mean=stat if mean is None else mean+stat
        boot=samples if boot is None else boot+samples
    return [dict(mean=v,interval=np.quantile(boot[:,i],[.025,.975]).tolist()) for i,v in enumerate(mean)]


def fit():
    files=[Path(__file__),Path(original.__file__),study.OUT/"inputs.json",study.OUT/"matrix.json"]
    league.write_locked(study.OUT/"fit-inputs.json",{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files})
    rows=records();models={}
    for s in data.SEEDS:
        for arm in ARMS:
            m=fit_one(rows,s,arm);models[s,arm]=m
            league.write_locked(study.OUT/f"{arm}-{s}.json",m)
    test=[];mapping=[]
    for r in rows:
        b=r["board"];y=r["y"];p=normalized(b);s=r["seed"]
        choices=[pick(b,design(b,s),models[s,a]) for a in ARMS]
        observed=study.signature(b["actual"])
        mapping.append(dict(index=r["index"],op=r["op"],held=r["held"],key=r["key"],
            mass=sum(b["mass"]),actual_in_top_two=observed in [study.signature(cmd) for cmd in b["replies"]]))
        if not r["held"]:continue
        g=p@y.mean(0);same=[];separate=[];switch=[]
        for first in itertools.combinations(range(study.DRAWS),2):
            rest=[i for i in range(study.DRAWS) if i not in first]
            selection=y[list(first)].mean(0);fresh=y[rest].mean(0)
            common=int((p@selection).argmax());by_reply=selection.argmax(1)
            same.append(p@(fresh[:,common]-fresh[:,0]))
            separate.append(p@(fresh[np.arange(2),by_reply]-fresh[:,0]))
            switch.append(by_reply[0]!=by_reply[1])
        vals=[g[choices[0]]-g[0],g[choices[1]]-g[0],g[choices[1]]-g[choices[0]],
              np.mean(same),np.mean(separate),np.mean(separate)-np.mean(same),np.mean(switch)]
        test.append(dict(index=r["index"],key=r["key"],op=r["op"],picks=choices,v=vals))
    names=("average","conditional","conditional_minus_average","common_draw_choice","reply_draw_choice",
           "value_of_observing_reply","different_choices")
    result=dict(fit_positions=sum(not r["held"] for r in rows),held_positions=len(test),terminal_games=len(rows)*study.DRAWS*8,
                validation=dict(zip(names,paired(test),strict=True)),examples=test,coverage=mapping)
    league.write_locked(study.OUT/"branches.json",result)
    print(result["fit_positions"],result["held_positions"],result["validation"],flush=True)


@functools.lru_cache(maxsize=8)
def model(arm,s):return data.read(study.OUT/f"{arm}-{s}.json")


def policy(arm,s,own,foe,audit=None):
    parent=study.policy(s,own,foe)
    spec=model(arm,s)
    def act(m,view,raw):
        def plan(*args):
            res,rec=study.mixed.search.capture(*args)
            b=study.describe(raw,s,view,res,rec)
            if b is None:return res
            b["embeddings"]={s:b["embedding"]};k=pick(b,design(b,s),spec)
            if audit is not None:
                audit["eligible"]+=1;audit["changed"]+=int(k!=0)
            return dict(res,action=b["actions"][k])
        with patch.object(league,"plan",plan):return parent(m,view,raw)
    return act


@torch.no_grad()
def trial(t):
    r,j=t;control=data.read(study.cross.incumbent.trial_path("modalreply",r,j))
    assert all(control[k]==r[k] for k in r)
    for arm in ARMS:
        dest=study.RUN/"validation"/arm/f"{r['index']}-{j}.json"
        if dest.exists():continue
        audit=dict(eligible=0,changed=0)
        act=policy(arm,r["seed"],r["own"],r["foe"],audit)
        m=data.Match();league.league_opponent(m,r["op"],r["own"],r["foe"])
        sim=control["sim"];m.reset(r["own"],r["foe"],sim,r["seat"],preview="native")
        assert (m.lineup,m.opponent.lineup)==(control["lineup"],control["opp_lineup"])
        torch.manual_seed(sim+700000000)
        while True:
            done,reward=m.step(act(m,m.view,data.batch_obs(m.obs())))
            if done:break
        league.write_locked(dest,dict(**r,arm=arm,rep=j,sim=sim,lineup=m.lineup,opp_lineup=m.opponent.lineup,
                            reward=reward,original=control["reward"],**audit))


def select(jobs):
    fixtures=[r for r in data.fixture_bank() if r["validation"]]
    tasks=[(r,j) for r in fixtures for j in (0,1)]
    study.pool(trial,tasks,jobs)
    rows=[]
    for r,j in tasks:
        a,b=[data.read(study.RUN/"validation"/arm/f"{r['index']}-{j}.json") for arm in ARMS]
        assert all(a[k]==b[k] for k in ("original","sim","lineup","opp_lineup","seat","seed","own","foe"))
        rows.append(dict(**r,rep=j,sim=a["sim"],lineup=a["lineup"],opp_lineup=a["opp_lineup"],
            scores=[(1+x)/2 for x in (a["original"],a["reward"],b["reward"])],
            changed=[a["changed"],b["changed"]],eligible=[a["eligible"],b["eligible"]]))
    weights=data.read(league.OUT/"weights.json")["weights"]
    rng=np.random.default_rng(79227543);boot=np.zeros((20000,3));avg=np.zeros(3)
    for op,w in weights.items():
        x=np.array([np.mean([v["scores"] for v in rows if v["index"]==r["index"]],0) for r in fixtures if r["op"]==op])
        avg+=w*x.mean(0);boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    assert np.isclose(avg[0],data.read(study.cross.incumbent.OUT/"selection.json")["scores"]["modalreply"])
    best=1+int(avg[2]>avg[1]);selected=ARMS[best-1] if avg[best]-avg[0]>=.01 else None
    ds={}
    for k,i,j in (("average",1,0),("conditional",2,0),("conditional_minus_average",2,1)):
        ds[k]=dict(delta=avg[i]-avg[j],interval=np.quantile(boot[:,i]-boot[:,j],[.025,.975]).tolist())
    league.write_locked(study.OUT/"selection.json",dict(scores=dict(zip(("incumbent",*ARMS),avg.tolist())),
                      paired=ds,selected=selected,fixtures=rows))
    print(avg,selected,flush=True)


def version(arm,s):
    refs=[study.OUT/"fit-inputs.json",study.OUT/"selection.json",study.OUT/f"{arm}-{s}.json",
          study.cross.incumbent.OUT/"versions"/f"modalreply-{s}.json"]
    p=study.OUT/"versions"/f"{arm}-{s}.json"
    league.write_locked(p,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    return p


def play(job):
    arm,t=job
    if arm=="parent":return study.cross.incumbent.ev.play(job)
    def factory(mode,s,own,foe,role,checkpoint=None):
        if role!="candidate":return data.context.ORIGINAL(mode,s,own,foe,role,checkpoint)
        return policy(arm,s,own,foe)
    with patch.object(league,"battle_policy",factory):league.play(t)


def report():
    assert all(int((study.RUN/f"{k}.status").read_text())==0 for k in ("smoke","roots","endings","fit","select","screen"))
    v=data.read(study.OUT/"verified.json");s=data.read(study.OUT/"selection.json");b=data.read(study.OUT/"branches.json")
    md=["# Training joint move values against specific opposing replies","",
        f"The training bank contained {b['fit_positions']} fitting and {b['held_positions']} roster-disjoint validation positions from games against the two archived champions. All four allied orders were crossed with both public opposing orders. Their four matched draws per cell produced {b['terminal_games']:,} finished games.",
        "","| Full-game validation policy | Weighted win rate | Change from incumbent, points [paired 95%] |",
        "|---|---:|---:|",f"| Frozen incumbent | {s['scores']['incumbent']:.2%} | Reference |"]
    for arm,title,k in zip(ARMS,NAMES,("average","conditional"),strict=True):
        d=s["paired"][k];lo,hi=d["interval"]
        md.append(f"| {title} | {s['scores'][arm]:.2%} | {100*d['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] |")
    d=s["paired"]["conditional_minus_average"]
    md+=["",f"Giving the critic the opposing reply during fitting changed full-game validation by {100*d['delta']:+.2f} points [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}] relative to the averaged critic. At play both have only the public forecast.",
        "","| Same-board test on withheld positions | Terminal gain, points [paired 95%] |","|---|---:|"]
    for k,title in (("average","Averaged critic vs original move"),("conditional","Conditional critic vs original move"),
                    ("value_of_observing_reply","Choosing on two draws with the reply revealed vs averaged, tested on fresh draws")):
        d=b["validation"][k];md.append(f"| {title} | {100*d['mean']:+.2f} [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}] |")
    h=[r for r in b["coverage"] if r["held"]]
    md+=["",f"On the {len(h)} usable validation positions the top two public replies carried {np.mean([r['mass'] for r in h]):.1%} of forecast probability on average and contained the champion’s executed reply in {sum(r['actual_in_top_two'] for r in h)} cases. Training could require both public replies to be legal in the real fixture. Deployment always uses only its public hypotheses.",
        "",f"The independent validation used 64 complete matchups with two simulator repetitions, native BC fours and five opponents. The promotion threshold was one weighted percentage point."]
    if v["screen"]:md+=["",f"The selected model scored {v['screen']['weighted_score']:.2%} on the separate 640-game league."]
    else:md+=["","Neither model reached the promotion threshold for the 640-game league."]
    if v["confirmation"]:md+=["",f"Independent confirmation scored {v['confirmation']['weighted_score']:.2%} over 1,280 games."]
    md+=["","[Protocol](protocol.md) · [All fitting and branch-validation teams, fours, replies and exclusions](matrix.json) · [Full-game validation team matrix and outcomes](selection.json) · [Frozen league roster pairings](../sketch5-mb-contextual-reply-learning/team-matrices.json) · [Held-out payoff comparisons](branches.json) · [Verified league result](verified.json)"]
    (study.OUT/"README.md").write_text("\n".join(md)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("fit","select","screen","report"));p.add_argument("--jobs",type=int,default=26)
    a=p.parse_args();data.init()
    if a.stage=="fit":fit()
    elif a.stage=="select":select(a.jobs)
    elif a.stage=="report":report()
    else:
        arm=data.read(study.OUT/"selection.json")["selected"]
        with patch.object(evaluation,"OUT",study.OUT),patch.object(evaluation,"ARM",arm),patch.object(evaluation,"play",play),patch.object(evaluation,"version",version):
            evaluation.screen(a.jobs)

