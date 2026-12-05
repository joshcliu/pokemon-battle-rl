"""Learn how much an allied command should use its first, second and third simulated leaf."""
import argparse
import functools
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_natural_actor_ppo as actor
import train_mb_joint_payoff as payoff
import mb_partner_proposals as league_eval

data,league,study=actor.data,actor.league,actor.study
inc=study.cross.incumbent
NAME="sketch5-mb-learned-horizon"
RUN,OUT=data.ROOT/"runs"/NAME,data.ROOT/"results"/NAME
ARMS=("globalhorizon","actionhorizon","lasthorizon")
TITLES=("Learned constant weights","Learned action-dependent weights","Third simulated turn only")
BASE=np.array(actor.ei.CONFIGS[actor.ei.MODE][2])
assert np.allclose(BASE,[.45,.30,.25])


def capture(*args):
    old=actor.ei.backed_up_values;payload={}
    def leaves(worlds,leaf,depth):
        values=old(worlds,leaf,depth)
        assert depth==3 and values.shape[1]==3
        payload["values"]=values
        return values
    with patch.object(actor.ei,"backed_up_values",leaves):
        res=data.ORIGINAL_PLANNER(*args)
    if res["ids"] is None:return res,None
    v=payload["values"]
    np.testing.assert_allclose(v@BASE,res["values"],rtol=0,atol=1.e-12)
    return res,v


def features(turn,orders,values):
    q=values.mean(1)
    board=[1.,np.clip((turn-4.)/6.,-1.,2.),(q.max()-.5)*2.,
           np.clip(np.mean(values[:,-1]-values[:,0])*5.,-1.,1.)]
    out=[]
    for cmd in orders:
        slots=[payoff.move_features(s) for s in cmd.split(",")]
        flags=np.stack([f for f,_ in slots])
        targets=[t for _,t in slots]
        same=float(len(targets)==2 and targets[0]>0 and targets[0]==targets[1])
        out.append([*board,*flags.mean(0),same,flags[:,0].prod(),flags[:,1].max()*flags[:,0].max()])
    return np.array(out)


def root_path(i):return RUN/"observations"/f"{i}.json"


@torch.no_grad()
def reconstruct(i):
    if root_path(i).exists():return
    r=study.root(i);collected={}
    policy=inc.policy(r["seed"],r["own"],r["foe"],"modalreply")
    m=data.Match(independent=True);league.league_opponent(m,r["op"],r["own"],r["foe"])
    try:
        for k,b in r["boards"].items():
            m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
            assert (m.lineup,m.opponent.lineup)==(r["lineup"],r["opp_lineup"])
            for step in b["prefix"]:m.battle.step(step["choices"])
            assert study.cross.replay.observation(m)==b["digest"]
            details={}
            def plan(*args):
                res,v=capture(*args)
                assert v is not None
                actions=res["pairs"][res["ids"]].tolist()
                orders=[league.text_choice(m.view,a).removeprefix("/choose ") for a in actions]
                selected=[actions.index(a) for a in b["actions"]]
                original=res["values"]+res["gap"]
                np.testing.assert_allclose(original[selected],b["scores"],atol=1.e-9,rtol=0)
                centered=v-v.mean(0)
                details.update(values=centered[selected].tolist(),prior=np.asarray(res["gap"])[selected].tolist(),
                               features=features(m.battle.turn,orders,v)[selected].tolist(),selected=selected,
                               orders=b["orders"],all_orders=orders,digest=b["digest"],turn=b["turn"],
                               starting_weights=BASE.tolist(),original=b["scores"])
                return res
            with patch.object(league,"plan",plan):
                chosen=policy(m,m.view,data.batch_obs(m.obs()))
            assert chosen==b["actions"][0]
            collected[k]=details
    finally:m.battle.close()
    league.write_locked(root_path(i),collected)


def roots(jobs):
    matrix=data.read(study.OUT/"matrix.json")
    files=[Path(__file__),OUT/"protocol.md",study.OUT/"matrix.json",actor.breadth.base.source.OUT/"natural.json",
           *[inc.OUT/"versions"/f"modalreply-{s}.json" for s in data.SEEDS]]
    league.write_locked(OUT/"inputs.json",{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files})
    study.pool(reconstruct,[r["index"] for r in matrix if r["boards"] and not root_path(r["index"]).exists()],jobs)
    n=sum(len(data.read(root_path(r["index"]))) for r in matrix if r["boards"])
    assert n==219
    print("matched all",n,"search roots",flush=True)


def records():
    bank=data.read(actor.breadth.base.source.OUT/"natural.json")["outcomes"]
    all_rows=[]
    for r in data.read(study.OUT/"matrix.json"):
        if not r["boards"]:continue
        for k,b in data.read(root_path(r["index"])).items():
            all_rows.append(dict(index=r["index"],key=k,op=r["op"],held=r["validation"],b=b,
                                 y=np.mean(bank[f"{r['index']}-{k}"],axis=0)))
    return all_rows


def model_fit(rows,arm):
    fit=[r for r in rows if not r["held"]];weights=[]
    for r in fit:
        matches={x["index"] for x in fit if x["op"]==r["op"]}
        positions=sum(x["index"]==r["index"] for x in fit)
        weights.append(1/(2*len(matches)*positions))
    w=torch.tensor(weights,dtype=torch.float64);assert torch.isclose(w.sum(),w.new_tensor(1.))
    x,v,prior=[torch.tensor(np.asarray([r["b"][key] for r in fit]),dtype=torch.float64) for key in ("features","values","prior")]
    y=torch.tensor(np.stack([r["y"] for r in fit]),dtype=v.dtype);y-=y.mean(1,keepdim=True)
    if arm==ARMS[0]:x=x[:,:,:1]
    ref=torch.tensor(BASE,dtype=v.dtype)
    base=(prior+v@ref)/.06
    logref=base.log_softmax(1)
    theta=torch.nn.Parameter(torch.zeros(x.shape[2],3,dtype=v.dtype))
    opt=torch.optim.Adam([theta],lr=.035)
    for _ in range(220):
        opt.zero_grad()
        depth=(ref.log()+2.5*(x@theta).tanh()).softmax(2)
        logp=((prior+(depth*v).sum(2))/.06).log_softmax(1)
        p=logp.exp();kl=(p*(logp-logref)).sum(1)
        loss=w@(-(p*y).sum(1)+.08*kl)+.003*theta.square().sum()
        loss.backward();opt.step()
    return theta.detach().tolist()


def score(arm,v,prior,x,model):
    if arm==ARMS[2]:
        d=np.tile([0.,0.,1.],(len(v),1))
    else:
        if arm==ARMS[0]:x=x[:,:1]
        z=np.log(BASE)+2.5*np.tanh(x@model)
        e=np.exp(z-z.max(1,keepdims=True))
        d=e/e.sum(1,keepdims=True)
    return prior+(d*v).sum(1),d


def fit():
    rows=records();params={a:model_fit(rows,a) for a in ARMS[:2]}
    league.write_locked(OUT/"learned.json",params)
    hold=[]
    for r in rows:
        if not r["held"]:continue
        b=r["b"];ks=[];mixes=[]
        for arm in ARMS:
            z,d=score(arm,np.array(b["values"]),np.array(b["prior"]),np.array(b["features"]),params.get(arm))
            k=int(z.argmax());ks.append(k);mixes.append(d[k].tolist())
        hold.append(dict(index=r["index"],key=r["key"],op=r["op"],choices=ks,weights=mixes,
                         v=(r["y"][ks]-r["y"][0]).tolist()))
    ms=dict(zip(ARMS,payoff.paired(hold),strict=True))
    league.write_locked(OUT/"branches.json",dict(validation=ms,records=hold))
    print(ms,flush=True)


@functools.lru_cache(maxsize=1)
def models():return data.read(OUT/"learned.json")


def policy(arm,s,own,foe,audit):
    parent=inc.policy(s,own,foe,"modalreply")
    params=models().get(arm)
    def act(m,view,obs):
        def plan(*args):
            res,v=capture(*args)
            if v is None:return res
            actions=res["pairs"][res["ids"]].tolist()
            orders=[league.text_choice(view,a).removeprefix("/choose ") for a in actions]
            z,_=score(arm,v-v.mean(0),np.asarray(res["gap"]),features(m.battle.turn,orders,v),params)
            k=int(z.argmax())
            audit["searched"]+=1;audit["changed"]+=int(actions[k]!=res["action"])
            return dict(res,action=actions[k])
        with patch.object(league,"plan",plan):return parent(m,view,obs)
    return act


def path(r,j,arm):return RUN/"validation"/arm/f"{r['index']}-{j}.json"


@torch.no_grad()
def trial(t):
    r,j,arm=t;dest=path(r,j,arm)
    if dest.exists():return
    og=data.read(inc.trial_path("modalreply",r,j))
    assert all(og[k]==v for k,v in r.items())
    audit=dict(changed=0,searched=0);act=policy(arm,r["seed"],r["own"],r["foe"],audit)
    m=data.Match();league.league_opponent(m,r["op"],r["own"],r["foe"])
    m.reset(r["own"],r["foe"],og["sim"],r["seat"],preview="native")
    assert (m.lineup,m.opponent.lineup)==(og["lineup"],og["opp_lineup"])
    torch.manual_seed(og["sim"]+700000000)
    while True:
        done,reward=m.step(act(m,m.view,data.batch_obs(m.obs())))
        if done:break
    league.write_locked(dest,dict(**r,rep=j,arm=arm,sim=og["sim"],lineup=m.lineup,opp_lineup=m.opponent.lineup,
                        score=(1+reward)/2,original=(1+og["reward"])/2,**audit))


def select(jobs):
    fixtures=[r for r in data.fixture_bank() if r["validation"]]
    tasks=[(r,j,a) for r in fixtures for j in (0,1) for a in ARMS if not path(r,j,a).exists()]
    study.pool(trial,tasks,jobs)
    rows=[]
    for r in fixtures:
        for j in (0,1):
            gs=[data.read(path(r,j,a)) for a in ARMS]
            assert all(all(g[k]==gs[0][k] for k in ("sim","seat","lineup","opp_lineup","original")) for g in gs)
            rows.append(dict(**r,rep=j,sim=gs[0]["sim"],lineup=gs[0]["lineup"],opp_lineup=gs[0]["opp_lineup"],
                             scores=[gs[0]["original"],*[g["score"] for g in gs]],changed=[g["changed"] for g in gs]))
    mean=np.zeros(4);boot=np.zeros((20000,4));rng=np.random.default_rng(482691)
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        x=np.stack([np.mean([v["scores"] for v in rows if v["index"]==r["index"]],axis=0) for r in fixtures if r["op"]==op])
        mean+=w*x.mean(0);boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    arms=("incumbent",*ARMS);results=dict(zip(arms,mean.tolist()))
    assert np.isclose(mean[0],data.read(inc.OUT/"selection.json")["scores"]["modalreply"])
    paired={arm:dict(delta=mean[i]-mean[0],interval=np.quantile(boot[:,i]-boot[:,0],[.025,.975]).tolist()) for i,arm in enumerate(arms) if i}
    best=max(ARMS,key=results.get);selected=best if results[best]-mean[0]>=.01 else None
    league.write_locked(OUT/"selection.json",dict(scores=results,paired=paired,selected=selected,fixtures=rows))
    print(results,selected,flush=True)


def version(arm,s):
    files=[OUT/"inputs.json",OUT/"selection.json",OUT/"learned.json",inc.OUT/"versions"/f"modalreply-{s}.json"]
    dest=OUT/"versions"/f"{arm}-{s}.json";league.write_locked(dest,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files});return dest


def play(t):
    arm,task=t
    if arm=="parent":return inc.ev.play(t)
    def factory(mode,s,own,foe,role,checkpoint=None):
        if role!="candidate":return data.context.ORIGINAL(mode,s,own,foe,role,checkpoint)
        return policy(arm,s,own,foe,dict(changed=0,searched=0))
    with patch.object(league,"battle_policy",factory):league.play(task)


def report():
    assert all(int((RUN/f"{s}.status").read_text())==0 for s in ("roots","fit","select","screen"))
    s=data.read(OUT/"selection.json");b=data.read(OUT/"branches.json");v=data.read(OUT/"verified.json")
    md=["# Learning which simulated turn matters for a joint move","","All arms used identical proposed joint moves, forecast worlds and frozen leaf values. Only the contribution of the three simulated turns changed. The fitted rules trained on naturally continued terminal wins from 155 positions and were checked on 64 separate positions.","",
        "| Policy | Weighted score on 128 full games | Full-game change, points [paired 95%] | Held-out branch change, points |",
        "|---|---:|---:|---:|",f"| Incumbent’s 45/30/25 weighting | {s['scores']['incumbent']:.2%} | Reference | Reference |"]
    for a,title in zip(ARMS,TITLES,strict=True):
        d=s["paired"][a]
        md.append(f"| {title} | {s['scores'][a]:.2%} | {100*d['delta']:+.2f} [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}] | {100*b['validation'][a]['mean']:+.2f} |")
    if v["screen"]:md+=["",f"The selected rule scored {v['screen']['weighted_score']:.2%} in the 640-game league."]
    else:md+=["","No rule gained the full point required for league promotion."]
    if v["confirmation"]:md+=["",f"The independent 1,280-game confirmation scored {v['confirmation']['weighted_score']:.2%}."]
    md+=["","[Protocol](protocol.md) · [Exact training teams and lineups](../sketch5-mb-joint-payoff/matrix.json) · [Exact validation games, fours and seeds](selection.json) · [League fixtures](../sketch5-mb-contextual-reply-learning/team-matrices.json) · [Verified league result](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("roots","fit","select","screen","report"))
    ap.add_argument("--jobs",type=int,default=20);a=ap.parse_args();data.init();RUN.mkdir(parents=True,exist_ok=True)
    if a.stage=="roots":roots(a.jobs)
    elif a.stage=="fit":fit()
    elif a.stage=="select":select(a.jobs)
    elif a.stage=="report":report()
    else:
        arm=data.read(OUT/"selection.json")["selected"]
        with patch.object(league_eval,"OUT",OUT),patch.object(league_eval,"ARM",arm),patch.object(league_eval,"play",play),patch.object(league_eval,"version",version):
            league_eval.screen(a.jobs)

