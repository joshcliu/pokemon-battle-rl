"""Pool physical-action terminal credit across four frozen PPO backbones."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import eval_mb_rollout_precision as existing
import mb_rollout_precision as prior

data,league,s=prior.data,prior.league,prior.s
NAME="sketch5-mb-shared-rollout-credit"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
BASE,WIDE,PRECISE=prior.BASE,prior.WIDE,prior.DEEP
SHARED,SHARED_PRECISE,PARTIAL="sharedterminalheadwide","sharedterminalheadprecise","partialterminalheadwide"
ARMS=BASE,WIDE,PRECISE,SHARED,SHARED_PRECISE,PARTIAL


def lock():
    refs=[Path(__file__),OUT/"protocol.md",prior.OUT/"inputs.json",prior.broad.OUT/"inputs.json",
          prior.OUT/"training-counts.json",prior.previous.OUT/"held-turn-inputs.json",
          *[prior.modelpath(prior.DEEP,k) for k in data.SEEDS],
          *[prior.broad.OUT/"models"/f"{prior.previous.JOINT}-{k}.json" for k in data.SEEDS]]
    matrix=data.read(prior.OUT/"inputs.json")["matrix"]
    league.write_locked(OUT/"inputs.json",dict(matrix=matrix,hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs}))


def modelpath(arm,omit=None):
    return OUT/"models"/f"{arm}-{'all' if omit is None else 'omit'+str(omit)}.json"


def fit(arm,omit=None):
    precise=arm==SHARED_PRECISE
    roster=(prior.OUT if precise else prior.broad.OUT)/"inputs.json"
    rows=[r for r in data.read(roster)["training"] if r["seed"]!=omit]
    seeds=sorted({r["seed"] for r in rows});groups=len(seeds)
    boards=[data.load_gzip(prior.broad.fit_board(r["index"])) for r in rows]
    targets=[data.read((prior.targets if precise else prior.broad.fit_target)(r["index"])) for r in rows]
    assert all(b["digest"]==z["digest"] for b,z in zip(boards,targets,strict=True))
    arr=lambda xs:torch.as_tensor(np.asarray(xs),dtype=torch.float32)
    x=arr([b["p"] for b in boards]);c=arr([b["c"] for b in boards])
    q=arr([np.mean(z["draws"],axis=0) for z in targets])
    q=q-q[:,0,0,None,None]
    feasible=arr([[a!=b for a,b in board["actions"]] for board in boards])
    weights=data.read(league.OUT/"weights.json")["weights"]
    w=arr([weights[r["op"]]/(groups*sum(t["op"]==r["op"] and t["seed"]==r["seed"] for t in rows)) for r in rows])
    np.testing.assert_allclose(float(w.sum()),1.,atol=1e-6)
    p0,c0=arr(prior.pilot.old.LOG_PRIOR),arr(prior.previous.KEEP)
    index=torch.tensor([seeds.index(r["seed"]) for r in rows])
    p=torch.zeros(x.shape[-1],requires_grad=True);a=torch.zeros(c.shape[-1],requires_grad=True)
    # The common head is identical for each seed unless the residual treatment is active.
    u=torch.zeros((groups,len(p)),requires_grad=arm==PARTIAL)
    v=torch.zeros((groups,len(a)),requires_grad=arm==PARTIAL)
    optimizer=torch.optim.Adam([p,a,*([u,v] if arm==PARTIAL else [])],lr=.015)
    for _ in range(24):
        proposal=(p0+(x*(p+u[index])[:,None,:]).sum(-1)).log_softmax(-1)
        logits=(c*(a+v[index])[:,None,:]).sum(-1)
        final=(c0+torch.stack([torch.zeros_like(logits),logits],-1)).log_softmax(-1)
        pr,fr=proposal.exp(),final.exp()
        value=(pr[:,:,None]*fr*q).sum((1,2))
        klp=(pr*(proposal-p0)).sum(-1)
        klc=(p0.exp()*feasible*(fr*(final-c0)).sum(-1)).sum(-1)
        loss=(w*(-value+.20*(klp+klc))).sum()+.002*(p.square().sum()+a.square().sum())
        if arm==PARTIAL:
            loss=loss+.008*(u.square().sum(-1)+v.square().sum(-1)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    league.write_locked(modelpath(arm,omit),dict(arm=arm,omit=omit,seeds=seeds,boards=len(rows),
        indices=[r["index"] for r in rows],proposal=p.detach().tolist(),chooser=a.detach().tolist(),
        proposal_residuals=u.detach().tolist(),chooser_residuals=v.detach().tolist()))


def parameters(arm,seed,omit=None):
    ck=data.read(modelpath(arm,omit))
    p,a=np.array(ck["proposal"],np.float32),np.array(ck["chooser"],np.float32)
    if arm==PARTIAL:
        j=ck["seeds"].index(seed)
        p+=np.asarray(ck["proposal_residuals"][j],np.float32)
        a+=np.asarray(ck["chooser_residuals"][j],np.float32)
    return p,a


def policy(k,arm,own,foe,audit):
    if arm in ARMS[:3]:
        return prior.policy(k,arm,own,foe,audit)
    player=prior.previous.Player(k,own,foe,BASE,audit)
    player.arm=prior.previous.JOINT
    player.params=parameters(arm,k)
    return lambda m,v,obs:player.play(m,v,obs)[0]


def transfer():
    rows=data.read(prior.previous.OUT/"held-turn-inputs.json")["fixtures"]
    training=data.read(prior.broad.OUT/"inputs.json")["training"]
    ids={r["index"] for r in training}; matchups={tuple(sorted((r["own"],r["foe"]))) for r in training}
    measured=[]
    for k in data.SEEDS:
        fit(SHARED,omit=k)
    for r in rows:
        i,k=r["index"],r["seed"]
        assert i not in ids and tuple(sorted((r["own"],r["foe"]))) not in matchups
        b=data.load_gzip(prior.previous.board_path(i));t=data.read(prior.previous.target_path(i))
        assert b["digest"]==t["digest"]
        q=np.mean(t["draws"],axis=0)
        ck=data.read(prior.broad.OUT/"models"/f"{prior.previous.JOINT}-{k}.json")
        params=[(np.array(ck["proposal"],np.float32),np.array(ck["chooser"],np.float32)),parameters(SHARED,k,omit=k),parameters(SHARED,k)]
        vals=[];actions=[]
        for p,c in params:
            j=int((prior.pilot.old.LOG_PRIOR+b["p"]@p).argmax())
            a=int(b["actions"][j][0]!=b["actions"][j][1] and prior.previous.KEEP[1]+b["c"][j]@c>prior.previous.KEEP[0])
            actions.append(b["actions"][j][a])
            vals.append(float(q[j,a]-q[0,0]))
        measured.append(dict(index=i,seed=k,op=r["op"],own=r["own"],foe=r["foe"],gains=vals,actions=actions))
    rng=np.random.default_rng(581384);point=np.zeros(3);boot=np.zeros((16000,3))
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        x=np.asarray([r["gains"] for r in measured if r["op"]==op]);point+=w*x.mean(0)
        boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    league.write_locked(OUT/"transfer.json",dict(boards=measured,estimates=point.tolist(),delta=point[1]-point[0],
        interval=np.quantile(boot[:,1]-boot[:,0],[.025,.975]).tolist()))


def path(r,a):
    if a in ARMS[:3]:return existing.path(r,a)
    return RUN/"games"/a/f"{r['index']}-{r['direction']}.json"


def game(job):
    runner=s.old.exp.games
    with patch.object(runner,"RUN",RUN),patch.object(runner,"policy",policy):
        runner.game(job)


def games(jobs):
    rows=data.read(OUT/"inputs.json")["matrix"]
    files=[OUT/"inputs.json",Path(__file__),*[modelpath(a) for a in ARMS[3:]]]
    league.write_locked(OUT/"game-lock.json",{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files})
    tasks=[(r,a) for r in rows for a in ARMS[3:] if not path(r,a).exists()]
    rng=np.random.default_rng(451023)
    s.old.exp.pool(game,[tasks[i] for i in rng.permutation(len(tasks))],jobs)


def select():
    rows=[]
    for r in data.read(OUT/"inputs.json")["matrix"]:
        gs=[data.read(path(r,a)) for a in ARMS]
        assert all(all(x[k]==v for k,v in r.items()) and x["lineup"]==gs[0]["lineup"] and x["opp_lineup"]==gs[0]["opp_lineup"] for x in gs)
        rows.append(dict(**r,lineup=gs[0]["lineup"],opp_lineup=gs[0]["opp_lineup"],scores=[x["score"] for x in gs],digests=[x["digest"] for x in gs]))
    d=existing.statistics(rows,ARMS,data.read(league.OUT/"weights.json")["weights"])
    p=np.asarray(d["panels"]);rates=d["scores"];floor=max(rates[a] for a in ARMS[:3])
    eligible=[a for j,a in enumerate(ARMS) if j>=3 and rates[a]>=floor+.01-1e-12 and np.all(p[:,j]>=p[:,0]-1e-12)]
    d["selected"]=max(eligible,key=rates.get) if eligible else None
    league.write_locked(OUT/"selection.json",d)


def version(a,k):
    files=[OUT/"selection.json",OUT/"game-lock.json",modelpath(a),OUT/"inputs.json"]
    dest=OUT/"versions"/f"{a}-{k}.json"
    league.write_locked(dest,{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files})
    return dest


def benchmark(job):
    driver=existing.previous.old.previous.onpolicy
    with patch.object(driver,"policy",policy):
        driver.benchmark(job)


def screen(jobs):
    driver=existing.previous.old.previous
    with patch.object(driver,"OUT",OUT),patch.object(driver,"version",version),patch.object(driver,"benchmark",benchmark):
        driver.screen(jobs)


def report():
    import sys
    assert all((RUN/f"{k}.status").read_text().strip()=="0" for k in ("lock","fit","transfer","games","select","screen"))
    cfg=data.read(OUT/"inputs.json");r=data.read(OUT/"selection.json");w=data.read(league.OUT/"weights.json")["weights"]
    for refs in (cfg["hashes"],data.read(OUT/"game-lock.json")):
        assert all(league.v1.filehash(data.ROOT/f)==h for f,h in refs.items())
    for a in ARMS:
        g=[data.read(path(row,a)) for row in cfg["matrix"]]
        rate=sum(z*np.mean([x["score"] for x in g if x["op"]==op]) for op,z in w.items())
        np.testing.assert_allclose(rate,r["scores"][a],atol=1e-12,rtol=0)
    v=existing.official(sys.modules[__name__],r["selected"],w)
    league.write_locked(OUT/"recount.json",dict(scores=r["scores"],official=v))
    h=data.read(OUT/"transfer.json")
    md=["# Sharing terminal credit across PPO backbones","","Each allocation used 2,175 native training continuations. Separate heads saw only their own backbone’s boards. The shared head saw all four backbones’ fitting boards, and the partially shared wide treatment added a regularized residual for each backbone. Scores cover the same four battle policies and native BC previews. A shared head is one fit across those policies.","",
        "| Training | First 128 games | Second 128 games | Pooled weighted score | Change vs original, points [paired 95%] |",
        "|---|---:|---:|---:|---:|"]
    labels=("Original proposer and search","Wide, separate heads","Precise, separate heads","Wide, shared head","Precise, shared head","Wide, shared head plus residuals")
    for i,(a,title) in enumerate(zip(ARMS,labels,strict=True)):
        d=r["paired"].get(a+"/"+BASE);md.append(f"| {title} | {r['panels'][0][i]:.2%} | {r['panels'][1][i]:.2%} | {r['scores'][a]:.2%} | {existing.display(d) if d else 'Reference'} |")
    md+=["",f"At fixed wide labels, pooling changed score by {existing.display(r['paired'][SHARED+'/'+WIDE])} points. At fixed precise labels the change was {existing.display(r['paired'][SHARED_PRECISE+'/'+PRECISE])} points. Allowing seed-specific residuals changed the wide shared score by {existing.display(r['paired'][PARTIAL+'/'+SHARED])} points.", "",
        f"On {len(h['boards'])} held training-roster positions, a head fitted exclusively on the other three backbones changed held terminal gain by {existing.display(h)} points relative to the original per-seed head.",
        "",f"The locked selection decision was {r['selected'] or 'no candidate advanced'}."]
    for key,z in v.items():md.append(f"The verified {key} score was {z['score']:.2%} on {z['games']} full games.")
    md+=["","[Protocol](protocol.md) · [All scores and paired comparisons](selection.json) · [Exact games, teams and native lineups](../"+prior.NAME+"/teams.md) · [Cross-backbone diagnostic](transfer.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("lock","fit","transfer","games","select","screen","report"));p.add_argument("--jobs",type=int,default=34)
    args=p.parse_args();data.init()
    if args.stage=="fit":
        for arm in ARMS[3:]:fit(arm)
    elif args.stage in ("games","screen"):
        (games if args.stage=="games" else screen)(args.jobs)
    else:
        {"lock":lock,"transfer":transfer,"select":select,"report":report}[args.stage]()

