"""Complete high-prior allied move combinations within the incumbent's eight-slot budget."""
import argparse
import itertools
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import mb_crossed_allies as crossed
import mb_expert_iteration as ei
import mb_reply_decode as incumbent

data,league = incumbent.data,incumbent.league
NAME = "sketch5-mb-partner-proposals"
RUN,OUT = data.ROOT/"runs"/NAME,data.ROOT/"results"/NAME
ARM = "partnerproposals"


def complete(ordinary, actions, ranked):
    if len(ordinary)!=8:return ordinary
    lookup={tuple(c):i for i,c in enumerate(actions)}
    rank={i:n for n,i in enumerate(ranked)}
    pool=list(ordinary[6:])
    squares=[]
    for anchor in ordinary[:6]:
        a,b=actions[anchor]
        choices=[]
        for end in ordinary:
            c,d=actions[end]
            if a==c or b==d or (a,d) not in lookup or (c,b) not in lookup:continue
            ids=frozenset((anchor,end,lookup[a,d],lookup[c,b]))
            # Permit only plausible newly introduced commands. Keep existing diversity choices.
            missing=[i for i in ids if i not in ordinary]
            if any(rank[i]>=24 for i in missing):continue
            pool.extend(sorted(missing,key=rank.get))
            choices.append((ids,1/(1+max(rank[i] for i in ids)/8)))
        squares.append(choices)
    pool=list(dict.fromkeys(pool))
    best=ordinary;best_score=-1.
    for pair in itertools.combinations(pool,2):
        candidate=[*ordinary[:6],*pair]
        present=set(candidate)
        score=sum(max((w for cells,w in blocks if cells<=present),default=0.) for blocks in squares)
        if score>best_score+1.e-10:
            best,best_score=candidate,score
    return best


def proposed_plan(model,obs,view,seed,prior,beta,audit=None):
    width,n,weights=ei.CONFIGS[ei.MODE]
    assert (width,n,len(weights))==(8,8,3)
    pairs,logp=ei.distribution(model,obs)
    phi=ei.mechanics(view,pairs)
    scores=logp.numpy()+phi@ei.fitted(seed)
    ranked=scores.argsort()[::-1].tolist()
    fallback=dict(action=pairs[ranked[0]].tolist(),pairs=pairs,ids=None,worlds=0)
    if len(pairs)<2 or any(view.force_switch):return fallback
    pos=ei.projection(view)
    if not ei.valid(pos):return fallback
    # Reproduce the frozen proposer's initial list before adjusting its last two entries.
    ids=list(dict.fromkeys([ranked[0],int(logp.argmax()),int(phi[:,0].argmax()),*ranked]))[:4]
    acts=pairs.numpy()
    while len(ids)<min(width,len(ranked)):
        distance=(acts[:,None,:]!=acts[ids][None,:,:]).sum(2).min(1)
        diverse=scores+.8*distance
        diverse[ids]=-np.inf
        ids.append(int(diverse.argmax()))
    original=ids
    ids=complete(original,acts,ranked)
    assert len(set(ids))==len(original) and ids[:6]==original[:6]
    orders=[ei.text_choice(view,acts[i].tolist()).removeprefix("/choose ") for i in ids]
    worlds=ei.engine().forecast(pos,orders,ei.public_beliefs(view,pos,prior,n),len(weights))
    if len(worlds)<2:return dict(fallback,worlds=len(worlds))
    values=ei.backed_up_values(worlds,beta,len(weights))@weights
    gap=.025*(scores[ids]-scores[ids[0]])
    best=int((values+gap).argmax());action=acts[ids[best]].tolist()
    if audit is not None:
        audit["searched"]+=1;audit["changed_slots"]+=int(ids!=original)
        audit["new_chosen"]+=int(ids[best] not in original)
        audit["eligible"]+=int(bool(crossed.alternatives(acts[ids].tolist(),values+gap,best)))
        if audit["check"] and audit["searched"]==1:
            old=data.ORIGINAL_PLANNER(model,obs,view,seed,prior,beta)
            if old["ids"] is not None:
                assert old["ids"]==original
                if len(worlds)==old["worlds"]==8:
                    for k,i in enumerate(ids):
                        if i in original:
                            assert np.isclose(values[k],old["values"][original.index(i)],atol=1e-10)
                            assert np.isclose(gap[k],old["gap"][original.index(i)],atol=1e-10)
    return dict(action=action,pairs=pairs,ids=ids,values=values,gap=gap,worlds=len(worlds))


def policy(seed,own,foe,audit=None):
    actor=incumbent.policy(seed,own,foe,"modalreply")
    def act(m,v,raw):
        with patch.object(league,"plan",lambda *args:proposed_plan(*args,audit=audit)):
            return actor(m,v,raw)
    return act


def trial_file(r,j):
    return RUN/"games"/f"{r['index']}-{j}.json"


@torch.no_grad()
def trial(task):
    r,j,check=task
    dest=trial_file(r,j)
    if dest.exists():return
    control=data.read(incumbent.trial_path("modalreply",r,j))
    own,foe,seat,seed,op,sim=(control[k] for k in ("own","foe","seat","seed","op","sim"))
    assert all(r[k]==control[k] for k in r)
    audit=dict(searched=0,changed_slots=0,new_chosen=0,eligible=0,check=check)
    actor=policy(seed,own,foe,audit)
    m=data.Match();league.league_opponent(m,op,own,foe)
    m.reset(own,foe,sim,seat,preview="native")
    assert (m.lineup,m.opponent.lineup)==(control["lineup"],control["opp_lineup"])
    torch.manual_seed(sim+700000000)
    while True:
        done,reward=m.step(actor(m,m.view,data.batch_obs(m.obs())))
        if done:break
    league.v1.save(dest,dict(**r,rep=j,sim=sim,lineup=m.lineup,opponent_lineup=m.opponent.lineup,
                             reward=reward,control=control["reward"],audit=audit))


def select(jobs):
    fixtures=[r for r in data.fixture_bank() if r["validation"]]
    all_tasks=[(r,j,i<4 and j==0) for i,r in enumerate(fixtures) for j in (0,1)]
    refs=[Path(__file__),Path(crossed.__file__),OUT/"protocol.md",incumbent.OUT/"selection.json"]
    league.write_locked(OUT/"inputs.json",dict(fixtures=fixtures,files={
        str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs}))
    todo=[t for t in all_tasks if not trial_file(*t[:2]).exists()]
    rng=np.random.default_rng(642792)
    with ProcessPoolExecutor(jobs,mp_context=multiprocessing.get_context("spawn"),initializer=data.init) as pool:
        futures=[pool.submit(trial,todo[i]) for i in rng.permutation(len(todo))]
        for n,f in enumerate(as_completed(futures),1):
            f.result()
            if n%32==0 or n==len(futures):print(n,"/",len(futures),flush=True)
    rows=[data.read(trial_file(r,j)) for r,j,_ in all_tasks]
    weights=data.read(league.OUT/"weights.json")["weights"];scores=np.zeros(2);boot=np.zeros(12000)
    for op,w in weights.items():
        z=np.array([[[(g["control"]+1)/2,(g["reward"]+1)/2] for g in rows if g["index"]==r["index"]]
                    for r in fixtures if r["op"]==op]).mean(1)
        scores+=w*z.mean(0)
        d=z[:,1]-z[:,0];boot+=w*d[rng.integers(len(d),size=(len(boot),len(d)))].mean(1)
    assert np.isclose(scores[0],data.read(incumbent.OUT/"selection.json")["scores"]["modalreply"])
    result=dict(control=scores[0],candidate=scores[1],delta=scores[1]-scores[0],
                interval=np.quantile(boot,[.025,.975]).tolist(),selected=bool(scores[1]-scores[0]>=.01),
                audit={k:sum(r["audit"][k] for r in rows) for k in ("searched","changed_slots","new_chosen","eligible")},fixtures=rows)
    league.write_locked(OUT/"selection.json",result)
    print({k:v for k,v in result.items() if k!="fixtures"},flush=True)


def version(arm,s):
    refs=[Path(__file__),OUT/"inputs.json",OUT/"selection.json",incumbent.OUT/"versions"/f"modalreply-{s}.json"]
    p=OUT/"versions"/f"{arm}-{s}.json"
    league.write_locked(p,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    return p


def play(job):
    arm,t=job
    if arm=="parent":return incumbent.ev.play(job)
    def factory(mode,s,own,foe,role,checkpoint=None):
        if role!="candidate":return data.context.ORIGINAL(mode,s,own,foe,role,checkpoint)
        return policy(s,own,foe)
    with patch.object(league,"battle_policy",factory):league.play(t)


def screen(jobs):
    ref=incumbent.reference;ev=incumbent.ev.evaluation
    def run(arm,panel):
        with patch.object(ref,"pair",SimpleNamespace(OUT=OUT)),patch.object(ref,"version",version),patch.object(ref,"play",play):
            ref.run(arm,panel,jobs)
    score=confirm=None
    if data.read(OUT/"selection.json")["selected"]:
        run(ARM,"screen");score=ev.verify(ARM,"screen",640)
        score["against_incumbent"]=ev.compare(ev.label("modalreply"),ev.label(ARM),"screen",list(data.SEEDS))
        if score["weighted_score"]>=.70:
            run(ARM,"full");run("parent","full")
            with patch.dict(league.PANELS,{"confirmation":(5,9)}):confirm=ev.verify(ARM,"confirmation",1280)
    league.write_locked(OUT/"verified.json",dict(screen=score,confirmation=confirm))
    print("screen",score and score["weighted_score"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("select","screen"));ap.add_argument("--jobs",type=int,default=12)
    args=ap.parse_args();data.init();RUN.mkdir(parents=True,exist_ok=True)
    (select if args.stage=="select" else screen)(args.jobs)

