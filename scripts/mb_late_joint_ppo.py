"""Test whether specializing both decision heads for post-opening play improves full-game return."""
import argparse
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np
import torch

import eval_mb_physical_joint_ppo as previous

h=previous.study
c,j,data,league,s,ev=h.c,h.j,h.data,h.league,h.s,previous.ev
NAME="sketch5-mb-late-joint-ppo"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
BASE,ALWAYS,LATE,TRAINED=h.BASE,h.PHYSICAL,"afteropeningjointppo","latefitjointppo"
ARMS=(BASE,ALWAYS,LATE,TRAINED)
TITLES=("Ordinary search","Joint PPO throughout","All-turn fit, after turn two","Late-only fit, after turn two")


def lock():
    archive=data.read(c.OUT/"inputs.json");bank=sorted(data.read(s.OUT/"inputs.json")["validation_teams"])
    template=data.read(h.OUT/"inputs.json")["matrix"];blocked={c.pair(r) for r in archive["held"]+template}
    for folder in (c.OUT,c.replication.OUT,h.m.OUT,h.p.OUT):
        blocked.update(c.pair(r) for r in data.read(folder/"inputs.json")["matrix"])
    seen=set()
    for f in sorted((data.ROOT/"results").glob("sketch5-mb-*/inputs.json")):
        if f.parent==OUT:continue
        doc=data.read(f)
        if not isinstance(doc,dict):continue
        for key in ("matrix","cases"):
            collection=doc.get(key)
            if not isinstance(collection,list):continue
            for r in collection:
                if isinstance(r,dict) and r.get("own") in bank and r.get("foe") in bank:seen.add((r.get("seed"),r.get("op"),c.pair(r)))
    universe=sorted(set(combinations(bank,2))-blocked);rng=np.random.default_rng(73705113);used=set();matrix=[]
    for i in range(128):
        left,right=template[2*i:2*i+2]
        allowed=[v for v in universe if v not in used and (left["seed"],left["op"],v) not in seen]
        p=allowed[int(rng.integers(len(allowed)))];used.add(p)
        a,b=p if rng.integers(2) else p[::-1]
        for direction,r in enumerate((left,right)):
            matrix.append(dict(r,own=(a,b)[direction],foe=(b,a)[direction],sim=2024600000+47*i+direction))
    assert len(used)==128 and not blocked.intersection(used)
    refs=[OUT/"protocol.md",Path(__file__),Path(h.__file__),h.OUT/"components.json",h.OUT/"recount.json",
          h.OUT/(ALWAYS+".json"),c.OUT/"large-fit-lock.json"]
    refs.extend(sorted((h.RUN/"first-change").glob("*.json")))
    league.write_locked(OUT/"inputs.json",dict(matrix=matrix,training=archive["training"],archive=archive["archive"],hashes=j.manifest(refs)))


def optimize(d):
    a=torch.zeros(d["px"].shape[-1],dtype=torch.float64,requires_grad=True)
    b=torch.zeros(d["cx"].shape[-1],dtype=torch.float64,requires_grad=True)
    opt=torch.optim.Adam([a,b],lr=.015)
    for _ in range(40):
        prob=h.probabilities(d,a,b);gain,kl=h.objective(d,prob,ALWAYS)
        loss=(d["w"]*(-gain+.03*kl)).sum()+.002*(a.square().sum()+b.square().sum())
        opt.zero_grad();loss.backward();opt.step()
    return dict(proposer=(a/d["p_scale"]).detach().tolist(),chooser=(b/d["c_scale"]).detach().tolist())


def fit():
    d=h.bank();cfg=data.read(OUT/"inputs.json")
    records=[]
    for r in cfg["archive"]+cfg["training"]:
        i=r["index"];b=h.p.source_board(i) if i<1000 else c.source_board(i)
        if b is not None:records.append(dict(index=i,op=r["op"],seed=r["seed"],turn=b["turn"]))
    assert len(records)==len(d["w"])
    control=optimize(d);old=data.read(h.OUT/(ALWAYS+".json"))
    for k in control:np.testing.assert_allclose(control[k],old[k],rtol=0,atol=1e-10)
    ids=[i for i,r in enumerate(records) if r["turn"]>2]
    late={key:value if key.endswith("_scale") else value[ids] for key,value in d.items()}
    weights=data.read(league.OUT/"weights.json")["weights"]
    groups=[records[i]["op"] for i in ids];assert set(groups)==set(weights)
    late["w"]=torch.tensor([weights[op]/groups.count(op) for op in groups],dtype=torch.float64)
    assert abs(float(late["w"].sum())-1)<1e-9
    league.write_locked(OUT/"heads.json",optimize(late))
    league.write_locked(OUT/"fit.json",dict(eligible=len(ids),total=len(records),archived_late=sum(records[i]["index"]<1000 for i in ids),
                      all_turn_reproduced=True,distribution=records))


@lru_cache(maxsize=1)
def head():
    raw=data.read(OUT/"heads.json");return np.array(raw["proposer"],np.float32),np.array(raw["chooser"])


def policy(seed,arm,own,foe,audit):
    if arm in (BASE,ALWAYS):return h.policy(seed,arm,own,foe,audit)
    ordinary=h.policy(seed,BASE,own,foe,audit)
    if arm==LATE:learned=h.policy(seed,ALWAYS,own,foe,audit)
    else:
        assert arm==TRAINED
        with patch.object(h,"head",lambda _:head()):learned=h.policy(seed,ALWAYS,own,foe,audit)
    def act(match,view,obs):
        if view.turn<=2:return ordinary(match,view,obs)
        audit["late_requests"]=audit.get("late_requests",0)+1
        return learned(match,view,obs)
    return act


def path(r,arm):return RUN/"games"/arm/f"{r['index']}-{r['direction']}.json"


def game(job):
    runner=s.old.exp.games
    with patch.object(runner,"RUN",RUN),patch.object(runner,"policy",policy):runner.game(job)


def games(which,jobs):
    matrix=data.read(OUT/"inputs.json")["matrix"]
    refs=[Path(__file__),OUT/"inputs.json",h.OUT/(ALWAYS+".json")]
    arms=ARMS[:2] if which=="controls" else ARMS[2:]
    if which=="games":refs.append(OUT/"heads.json")
    league.write_locked(OUT/(which+"-lock.json"),j.manifest(refs))
    items=[(r,a) for r in matrix for a in arms if not path(r,a).exists()];rng=np.random.default_rng(67383931)
    s.old.exp.pool(game,[items[i] for i in rng.permutation(len(items))],jobs)


def held():
    rows=[];trunk=h.head(ALWAYS);new=head()
    for r in data.read(c.OUT/"held-boards.json"):
        i=r["index"];z=np.zeros(4);turn=None
        if r["eligible"]:
            b=data.load_gzip(j.rootpath(i));turn=c.source_board(i)["turn"];q=j.payoff(i).mean(0)
            x=np.concatenate((b["public"],b["latent"]),axis=-1)
            for k,(a,w) in enumerate((trunk,trunk,new),1):
                if k>1 and turn<=2:continue
                menu=h.staged.proposal_choice(b["p"],a);move=h.choice(x[menu],b["prior"][menu],w)
                z[k]=q[menu,move]-q[0,0]
        rows.append(dict(r,turn=turn,gain=z.tolist()))
    weights=data.read(league.OUT/"weights.json")["weights"];pt=np.zeros(4);boot=np.zeros((16000,4));rng=np.random.default_rng(73615)
    for op,w in weights.items():
        x=np.array([r["gain"] for r in rows if r["op"]==op]);pt+=w*x.mean(0)
        boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    effects={a:dict(delta=pt[k],interval=np.quantile(boot[:,k],[.025,.975]).tolist()) for k,a in enumerate(ARMS)}
    league.write_locked(OUT/"held.json",dict(rows=rows,effects=effects))


def select():
    rows=[]
    for r in data.read(OUT/"inputs.json")["matrix"]:
        g=[data.read(path(r,a)) for a in ARMS]
        assert all(all(v[k]==z for k,z in r.items()) and v["lineup"]==g[0]["lineup"] and v["opp_lineup"]==g[0]["opp_lineup"] for v in g)
        rows.append(dict(**r,lineup=g[0]["lineup"],opp_lineup=g[0]["opp_lineup"],scores=[v["score"] for v in g],
                         digests=[v["digest"] for v in g],audits=[v["audit"] for v in g]))
    z=ev.statistics(rows,ARMS,data.read(league.OUT/"weights.json")["weights"]);rate=z["scores"];panels=np.array(z["panels"])
    ok=(rate[TRAINED]>max(rate[ALWAYS],rate[LATE])+1e-12 and rate[TRAINED]>=rate[BASE]+.01-1e-12 and
        np.all(panels[:,3]>=panels[:,0]-1e-12) and data.read(OUT/"held.json")["effects"][TRAINED]["delta"]>0)
    z["selected"]=TRAINED if ok else None
    league.write_locked(OUT/"selection.json",z)


def version(arm,k):
    f=OUT/"versions"/f"{arm}-{k}.json"
    league.write_locked(f,j.manifest([OUT/"inputs.json",OUT/"heads.json",OUT/"selection.json",OUT/"held.json",Path(__file__)]))
    return f


def benchmark(job):
    driver=ev.previous.old.previous.onpolicy
    with patch.object(driver,"policy",policy):driver.benchmark(job)


def screen(jobs):
    driver=ev.previous.old.previous
    with patch.object(driver,"OUT",OUT),patch.object(driver,"version",version),patch.object(driver,"benchmark",benchmark):driver.screen(jobs)


def report():
    for k in ("lock","fit","controls","games","held-test","select","screen"):assert (RUN/(k+".status")).read_text().strip()=="0"
    cfg=data.read(OUT/"inputs.json");weights=data.read(league.OUT/"weights.json")["weights"]
    for manifest in (cfg["hashes"],data.read(OUT/"controls-lock.json"),data.read(OUT/"games-lock.json")):
        assert all(league.v1.filehash(data.ROOT/p)==v for p,v in manifest.items())
    z=data.read(OUT/"selection.json");diag=data.read(OUT/"held.json");f=data.read(OUT/"fit.json")
    for k,a in enumerate(ARMS):
        g=[data.read(path(r,a)) for r in cfg["matrix"]]
        assert all(v["score"]==r["scores"][k] and v["digest"]==r["digests"][k] for v,r in zip(g,z["fixtures"],strict=True))
        calc=sum(w*np.mean([v["score"] for v in g if v["op"]==op]) for op,w in weights.items())
        np.testing.assert_allclose(calc,z["scores"][a],atol=1e-12,rtol=0)
    official=ev.official(sys.modules[__name__],z["selected"],weights)
    league.write_locked(OUT/"recount.json",dict(scores=z["scores"],official=official))
    mod=previous.prior.prior;read=data.read
    with patch.object(mod,"OUT",OUT),patch.object(data,"read",side_effect=lambda path:read(c.OUT/"training-boards.json" if path==OUT/"training-boards.json" else path)):
        mod.team_matrix(cfg,diag,z)
    md=["# Does joint PPO work better after the opening?","",
        f"The original all-turn fit reproduced its coefficients. The late-only fit used {f['eligible']} of {f['total']} boards, including {f['archived_late']} positions with three measured shortlists. It used the same initialization, number of updates, optimizer, normalization and upper budget on search. Both gated players used ordinary search through turn two.","",
        "| Player | Single-turn gain on reused positions, points [95%] | First 128 | Second 128 | Pooled | Change vs ordinary search, points [95%] |","|---|---:|---:|---:|---:|---:|"]
    for k,(a,title) in enumerate(zip(ARMS,TITLES,strict=True)):
        delta=z["paired"].get(a+"/"+BASE)
        md.append(f"| {title} | {ev.display(diag['effects'][a])} | {z['panels'][0][k]:.2%} | {z['panels'][1][k]:.2%} | {z['scores'][a]:.2%} | {ev.display(delta) if delta else 'Reference'} |")
    md+=["",f"Keeping the opening fixed changed the all-turn learner's score by {ev.display(z['paired'][LATE+'/'+ALWAYS])} points. With the deployment rule fixed, fitting on late positions only changed the score by {ev.display(z['paired'][TRAINED+'/'+LATE])} points. The full-game panel used 128 fresh reciprocal roster pairs. The single-turn diagnostic reused the earlier positions.","",
        f"The registered promotion decision was **{z['selected'] or 'no candidate advanced'}**.","",
        "| Opponent | Ordinary | Always | Original fit late | Late fit late |","|---|---:|---:|---:|---:|"]
    for op,v in z["by_opponent"].items():md.append("| "+op+" | "+" | ".join(f"{n:.2%}" for n in np.mean(v,axis=0))+" |")
    for key,item in official.items():md+=["",f"The {key} score was {item['score']:.2%} on {item['games']:,} fixtures. [Official team matrix]({key}-team-matrix.md)"]
    md+=["","[Registered design](protocol.md) · [All teams, seeds and native fours](teams.md) · [Paired score comparisons](selection.json) · [Previous first-change replay intervention](../"+h.NAME+"/components.md)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n");print("\n".join(md),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("lock","fit","held","controls","games","select","screen","report"));ap.add_argument("--jobs",type=int,default=36)
    a=ap.parse_args();data.init()
    if a.stage in ("controls","games"):games(a.stage,a.jobs)
    elif a.stage=="screen":screen(a.jobs)
    else:{"lock":lock,"fit":fit,"held":held,"select":select,"report":report}[a.stage]()

