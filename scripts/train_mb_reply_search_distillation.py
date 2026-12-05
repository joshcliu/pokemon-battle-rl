"""Fit public reply scores to observed play with a matched champion ranking auxiliary loss."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_reply_search_distillation as study
import mb_reply_decode as incumbent
import mb_partner_proposals as evaluation
import train_mb_contextual_replies as base

data,league=study.data,study.league
ARMS=("replychoiceonly","replysearchteacher")
TEMP=.08
RIDGE=.025


def teacher_bank(b):
    manifest=data.read(study.OUT/"collection.json")["games"]
    hashes={r["index"]:r["sha256"] for r in manifest}
    records=data.read(data.OUT/"data.json")["fixtures"]
    tokens=torch.zeros((len(b["ids"]),8,2),dtype=torch.long)
    target=torch.zeros(tokens.shape[:2])
    offset=0
    for g in records:
        rows=data.load_gzip(data.filename(g,g["rep"]))["rows"]
        if g["rep"]==0 and g["index"] in hashes:
            path=study.path(g);assert league.v1.filehash(path)==hashes.pop(g["index"])
            for j,(t,old) in enumerate(zip(data.read(path)["rows"],rows,strict=True)):
                i=offset+j
                assert (t["request"],t["chosen"])==(old["request"],old["order"])
                ids=b["ids"][i]
                supported={}
                for pair,v in zip(t["tokens"],t["scores"],strict=True):
                    a,c=pair
                    if min(pair)<0 or not base.compatible(torch.tensor(a),torch.tensor(c)):continue
                    if not ((ids[:,0]==a).any(-1)&(ids[:,1]==c).any(-1)).any():continue
                    key=tuple(pair);supported[key]=max(supported.get(key,-np.inf),v)
                if len(supported)<2 or tuple(old["target"]) not in supported:continue
                cells=list(supported);k=len(cells)
                tokens[i,:k]=torch.tensor(cells)
                target[i,:k]=(torch.tensor(list(supported.values()))/TEMP).softmax(0)
        offset+=len(rows)
    assert not hashes and offset==len(tokens)
    return tokens,target


def distillation(z,ids,tokens,target):
    p=torch.stack([base.target_prob(z,ids,tokens[:,k]) for k in range(tokens.shape[1])],dim=1)
    supported=target>0
    logp=p.clamp_min(1e-20).log().masked_fill(~supported,-1.e6).log_softmax(1)
    return -(target*logp).sum(1)


def make_hidden(raw,b):
    layer=torch.nn.Linear(b["x"].shape[-1],48)
    layer.load_state_dict({k:torch.tensor(v) for k,v in raw["hidden"].items()})
    with torch.no_grad():
        return torch.cat([layer(b["x"][ix].float()).tanh().half()
                          for ix in torch.arange(len(b["x"])).split(64)])


def scorer(raw,hidden,theta):
    weight=torch.tensor(raw["output"]["weight"][0]);bias=raw["output"]["bias"][0]
    def score(b,ix):
        residual=hidden[ix].float()@(weight+theta)+bias
        return raw["temperature"]*b["prior"][ix].float()+residual.clamp(-8,8)
    return score


@torch.no_grad()
def assess(score,b,tokens,target):
    weights=data.read(league.OUT/"weights.json")["weights"]
    ns={};ts={};cs={}
    for op,w in weights.items():
        ix=(b["held"] & (b["op"]==league.OPPONENTS.index(op))).nonzero().flatten()
        nll=[];correct=[];ce=[]
        for j in ix.split(32):
            z=score(b,j);ids=b["ids"][j];y=b["y"][j];ok=b["support"][j]
            nll.extend((-base.target_prob(z,ids,y)[ok].clamp_min(1e-20).log()).tolist())
            guess=base.dense_probs(z,ids).flatten(1).argmax(1)
            correct.extend(((guess==47*y[:,0]+y[:,1]) & ok).tolist())
            valid=target[j].sum(1)>0
            if valid.any():ce.extend(distillation(z[valid],ids[valid],tokens[j][valid],target[j][valid]).tolist())
        ns[op]=np.mean(nll);ts[op]=np.mean(correct)
        if ce:cs[op]=np.mean(ce)
    assert set(cs)==set(league.OPPONENTS[-2:])
    return dict(exact_pair=sum(weights[o]*ts[o] for o in weights),nll=sum(weights[o]*ns[o] for o in weights),
                champion_teacher_ce=float(np.mean(list(cs.values()))))


def fit():
    refs=[Path(__file__),study.OUT/"inputs.json",study.OUT/"collection.json",Path(base.__file__),
          *[incumbent.OUT/"versions"/f"modalreply-{s}.json" for s in data.SEEDS]]
    league.write_locked(study.OUT/"fit-inputs.json",{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    b=base.bank();tokens,target=teacher_bank(b)
    ix=(~b["held"] & b["support"]).nonzero().flatten()
    eligible=target.sum(1)>0
    teachers=[(eligible & ~b["held"] & (b["op"]==league.OPPONENTS.index(o))).nonzero().flatten() for o in league.OPPONENTS[-2:]]
    assert all(len(j)>0 for j in teachers)
    metrics={}
    weights=base.importance(b,ix)
    for s in data.SEEDS:
        raw=data.read(base.checkpoint(s));hidden=make_hidden(raw,b)
        metrics[s]={}
        reference=scorer(raw,hidden,torch.zeros(48))
        metrics[s]["incumbent"]=assess(reference,b,tokens,target)
        for arm in ARMS:
            rng=torch.Generator().manual_seed(795294+s)
            theta=torch.zeros(48,requires_grad=True)
            opt=torch.optim.Adam([theta],lr=.003)
            score=scorer(raw,hidden,theta)
            for epoch in range(6):
                for order in torch.randperm(len(ix),generator=rng).split(64):
                    j=ix[order]
                    p=base.target_prob(score(b,j),b["ids"][j],b["y"][j])
                    loss=-(p.clamp_min(1e-20).log()*weights[j]).mean()+RIDGE*theta.square().sum()
                    # Draw the same indices in the two arms so optimizer order stays matched.
                    t=torch.cat([g[torch.randint(len(g),(16,),generator=rng)] for g in teachers])
                    if arm==ARMS[1]:
                        loss=loss+distillation(score(b,t),b["ids"][t],tokens[t],target[t]).mean()
                    opt.zero_grad();loss.backward();opt.step()
            updated=(torch.tensor(raw["output"]["weight"][0])+theta.detach()).tolist()
            params={**raw,"id":f"{arm}-{s}","output":{**raw["output"],"weight":[updated]}}
            league.write_locked(study.OUT/f"{arm}-{s}.json",params)
            metrics[s][arm]=assess(score,b,tokens,target)
        print("seed",s,metrics[s],flush=True)
    league.write_locked(study.OUT/"metrics.json",dict(seeds=metrics,fit_actions=len(ix),
        fit_teacher=sum(len(j) for j in teachers),held_teacher=int((eligible&b["held"]).sum()),held=int(b["held"].sum())))


def policy(arm,seed,own,foe):
    params=data.read(study.OUT/f"{arm}-{seed}.json")
    with patch.object(data,"service",lambda:incumbent.backend("modalreply")):
        return data.policy(seed,own,foe,params)


@torch.no_grad()
def trial(task):
    r,j=task
    control=data.read(incumbent.trial_path("modalreply",r,j))
    assert all(control[k]==r[k] for k in r)
    for arm in ARMS:
        dest=study.RUN/"games"/arm/f"{r['index']}-{j}.json"
        if dest.exists():continue
        actor=policy(arm,r["seed"],r["own"],r["foe"])
        m=data.Match();league.league_opponent(m,r["op"],r["own"],r["foe"])
        sim=control["sim"];m.reset(r["own"],r["foe"],sim,r["seat"],preview="native")
        assert (m.lineup,m.opponent.lineup)==(control["lineup"],control["opp_lineup"])
        torch.manual_seed(sim+700000000)
        while True:
            done,reward=m.step(actor(m,m.view,data.batch_obs(m.obs())))
            if done:break
        league.v1.save(dest,dict(**r,arm=arm,rep=j,sim=sim,lineup=m.lineup,opp_lineup=m.opponent.lineup,
                                 control=control["reward"],reward=reward))


def select(jobs):
    fixtures=[r for r in data.fixture_bank() if r["validation"]]
    tasks=[(r,j) for r in fixtures for j in (0,1)]
    rng=np.random.default_rng(782605)
    with ProcessPoolExecutor(jobs,mp_context=get_context("spawn"),initializer=data.init) as pool:
        fs=[pool.submit(trial,tasks[k]) for k in rng.permutation(len(tasks))]
        for n,f in enumerate(as_completed(fs),1):
            f.result()
            if n%32==0:print(n,"/",len(fs),flush=True)
    rows=[]
    for r,j in tasks:
        a,b=[data.read(study.RUN/"games"/arm/f"{r['index']}-{j}.json") for arm in ARMS]
        assert all(a[k]==b[k] for k in ("sim","lineup","opp_lineup","control","own","foe","seed"))
        rows.append(dict(**r,rep=j,sim=a["sim"],lineup=a["lineup"],opp_lineup=a["opp_lineup"],
                         rewards=[a["control"],a["reward"],b["reward"]]))
    weights=data.read(league.OUT/"weights.json")["weights"]
    mean=np.zeros(3);boot=np.zeros((20000,3))
    for op,w in weights.items():
        x=np.array([np.mean([(1+np.array(v["rewards"]))/2 for v in rows if v["index"]==r["index"]],0)
                    for r in fixtures if r["op"]==op])
        mean+=w*x.mean(0);boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    assert np.isclose(mean[0],data.read(incumbent.OUT/"selection.json")["scores"]["modalreply"])
    best=1+int(mean[2]>mean[1])
    selected=ARMS[best-1] if mean[best]-mean[0]>=.01 else None
    paired={}
    for k,a,b in (("hard_vs_control",1,0),("teacher_vs_control",2,0),("teacher_vs_hard",2,1)):
        paired[k]=dict(delta=mean[a]-mean[b],interval=np.quantile(boot[:,a]-boot[:,b],[.025,.975]).tolist())
    league.write_locked(study.OUT/"selection.json",dict(scores=dict(zip(("incumbent",*ARMS),mean.tolist())),
                       selected=selected,paired=paired,fixtures=rows))
    print(mean,selected,flush=True)


def version(arm,s):
    refs=[study.OUT/"fit-inputs.json",study.OUT/"selection.json",study.OUT/f"{arm}-{s}.json",
          incumbent.OUT/"versions"/f"modalreply-{s}.json"]
    p=study.OUT/"versions"/f"{arm}-{s}.json"
    league.write_locked(p,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    return p


def play(job):
    arm,t=job
    if arm=="parent":return incumbent.ev.play(job)
    def factory(mode,s,own,foe,role,checkpoint=None):
        if role!="candidate":return data.context.ORIGINAL(mode,s,own,foe,role,checkpoint)
        return policy(arm,s,own,foe)
    with patch.object(league,"battle_policy",factory):league.play(t)


def report():
    for stage in ("collect","fit","select","screen"):
        assert int((study.RUN/f"{stage}.status").read_text())==0
    metrics=data.read(study.OUT/"metrics.json");sel=data.read(study.OUT/"selection.json")
    result=data.read(study.OUT/"verified.json")
    md=["# Teaching the opponent model a champion’s joint move rankings","",
        f"The public student learned from {metrics['fit_actions']:,} supported observed joint commands. The second student also received the champion’s scores for alternative pairs on {metrics['fit_teacher']:,} fitting decisions. Both updated only the final output layer of the incumbent reply model.",
        "","| Opponent predictor | Exact pair on held-out decisions | Supported log loss | Held-out teacher cross-entropy | Full-game validation |",
        "|---|---:|---:|---:|---:|"]
    for arm,title in zip(("incumbent",*ARMS),("Frozen incumbent","Observed choice only","Observed choice and searched alternatives"),strict=True):
        z=[r[arm] for r in metrics["seeds"].values()]
        md.append(f"| {title} | {np.mean([r['exact_pair'] for r in z]):.2%} | {np.mean([r['nll'] for r in z]):.3f} | {np.mean([r['champion_teacher_ce'] for r in z]):.3f} | {sel['scores'][arm]:.2%} |")
    d=sel["paired"]["teacher_vs_hard"]
    md+=["",f"Adding search supervision changed the 128-game score by {100*d['delta']:+.2f} points [paired 95% interval {100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}]. Move accuracy uses {metrics['held']} roster-disjoint decisions and the teacher metric uses {metrics['held_teacher']} decisions with a supported shortlist."]
    if result["screen"]:md+=["",f"The selected policy scored {result['screen']['weighted_score']:.2%} on the 640-game league."]
    else:md+=["","Neither student gained the required one point over the incumbent for the 640-game league."]
    if result["confirmation"]:md+=["",f"The independent 1,280-game score was {result['confirmation']['weighted_score']:.2%}."]
    md+=["","[Protocol](protocol.md) · [Exact fitting fixtures](inputs.json) · [Held-out prediction metrics](metrics.json) · [Exact full-game validation teams, fours and outcomes](selection.json) · [League teams](../sketch5-mb-contextual-reply-learning/team-matrices.json) · [Verified league result](verified.json)"]
    (study.OUT/"README.md").write_text("\n".join(md)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("fit","select","screen","report"))
    ap.add_argument("--jobs",type=int,default=20);args=ap.parse_args();data.init()
    if args.stage=="fit":fit()
    elif args.stage=="select":select(args.jobs)
    elif args.stage=="report":report()
    else:
        arm=data.read(study.OUT/"selection.json")["selected"]
        with patch.object(evaluation,"OUT",study.OUT),patch.object(evaluation,"ARM",arm),patch.object(evaluation,"play",play),patch.object(evaluation,"version",version):
            evaluation.screen(args.jobs)

