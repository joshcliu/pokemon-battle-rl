"""Exchange the physics and reply-network spread priors in the original eight worlds."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import eval_mb_tournament_spreads as shared
import mb_tournament_spread_belief as parent

data,league,s=parent.data,parent.league,parent.s
NAME="sketch5-mb-spread-factorial"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
BASE,FULL,PHYSICS,REPLY=parent.BASE,parent.FULL,"learnedspreadphysics","learnedspreadreply"
ARMS=BASE,FULL,PHYSICS,REPLY
PARITY_BASE,PARITY_FULL="spreadbaselineparity","spreadfullparity"
fallen=parent.player.pilot.old.archived.prior.fallen.study


def lock():
    rows=data.read(parent.OUT/"inputs.json")["matrix"]
    refs=[Path(__file__),Path(parent.__file__),OUT/"protocol.md",parent.OUT/"inputs.json",parent.OUT/"fitted.json",parent.OUT/"calibration.json"]
    league.write_locked(OUT/"inputs.json",dict(matrix=rows,hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs}))


def policy(seed,arm,own,foe,audit):
    assert arm in (PHYSICS,REPLY,PARITY_BASE,PARITY_FULL)
    learned_actor=arm in (REPLY,PARITY_FULL)
    learned_world=arm in (PHYSICS,PARITY_FULL)
    target=[]
    def transform(sheet,prior):
        old=prior["profiles"];new=parent.revise(sheet,prior,FULL)["profiles"]
        target.extend(new if learned_world else old)
        chosen=new if learned_actor else old
        tagged=[{name:dict(sp,public_profile_position=(j,name)) for name,sp in profile.items()} for j,profile in enumerate(chosen)]
        return dict(prior,profiles=tagged)
    ref=parent.injected(seed,own,foe,audit,transform)
    service=fallen.backend(fallen.STATE)
    original=service.forecast
    def forecast(pos,orders,beliefs,depth):
        assert len(beliefs)==8 and depth==3
        revised=[]
        for world in beliefs:
            tables={};indices=set()
            for slot,spread in world["spreads"].items():
                j,name=spread["public_profile_position"]
                indices.add(j);tables[slot]=target[j][name]
            assert len(indices)==1 and len(tables)==6
            revised.append(dict(world,spreads=tables))
        audit["factor_worlds"]=audit.get("factor_worlds",0)+len(revised)
        return original(pos,orders,revised,depth)
    def act(m,v,obs):
        with patch.object(service,"forecast",forecast):
            return ref(m,v,obs)
    return act


def path(r,arm):
    if arm in (BASE,FULL):
        return shared.path(r,arm)
    return RUN/"games"/arm/f"{r['index']}-{r['direction']}.json"


def game(job):
    runner=s.old.exp.games
    with patch.object(runner,"RUN",RUN),patch.object(runner,"policy",policy):
        runner.game(job)


def play(stage,jobs):
    rows=data.read(OUT/"inputs.json")["matrix"]
    if stage=="parity":
        rows=[next(r for r in rows if r["seed"]==k and r["op"]==op) for k in data.SEEDS for op in league.OPPONENTS]
        arms=(PARITY_BASE,PARITY_FULL)
    else:
        arms=(PHYSICS,REPLY)
    files=[Path(__file__),OUT/"inputs.json",parent.OUT/"fitted.json"]
    league.write_locked(OUT/(stage+"-lock.json"),{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files})
    tasks=[(r,a) for r in rows for a in arms if not path(r,a).exists()]
    rng=np.random.default_rng(48566)
    s.old.exp.pool(game,[tasks[i] for i in rng.permutation(len(tasks))],jobs)
    if stage=="parity":
        counts={}
        for a,other in ((PARITY_BASE,BASE),(PARITY_FULL,FULL)):
            total=0
            for r in rows:
                actual,ref=data.read(path(r,a)),data.read(path(r,other))
                assert all(actual[k]==ref[k] for k in ("lineup","opp_lineup","digest","score"))
                total+=actual["audit"].get("factor_worlds",0)
            assert total>0
            counts[a]=dict(transcripts=len(rows),worlds=total)
        league.write_locked(OUT/"parity.json",counts)


def choose():
    rows=[]
    for r in data.read(OUT/"inputs.json")["matrix"]:
        g=[data.read(path(r,a)) for a in ARMS]
        assert all(all(x[k]==v for k,v in r.items()) and x["lineup"]==g[0]["lineup"] and x["opp_lineup"]==g[0]["opp_lineup"] for x in g)
        rows.append(dict(**r,lineup=g[0]["lineup"],opp_lineup=g[0]["opp_lineup"],scores=[x["score"] for x in g],digests=[x["digest"] for x in g]))
    weights=data.read(league.OUT/"weights.json")["weights"]
    stats=shared.experiments.statistics(rows,ARMS,weights)
    transformed=[dict(r,scores=[0.,r["scores"][0]+r["scores"][1]-r["scores"][2]-r["scores"][3]]) for r in rows]
    factorial=shared.experiments.statistics(transformed,("zero","interaction"),weights)
    stats["interaction"]=factorial["paired"]["interaction/zero"]
    p=np.asarray(stats["panels"]);rates=stats["scores"]
    available=[a for i,a in enumerate(ARMS) if i>=2 and rates[a]>=max(rates[BASE],rates[FULL])+.01-1e-12 and np.all(p[:,i]>=p[:,0]-1e-12)]
    stats["selected"]=max(available,key=rates.get) if available else None
    league.write_locked(OUT/"selection.json",stats)


def version(arm,k):
    assert arm in (PHYSICS,REPLY)
    files=[OUT/"selection.json",OUT/"games-lock.json",OUT/"parity.json",OUT/"inputs.json",parent.OUT/"fitted.json"]
    dest=OUT/"versions"/f"{arm}-{k}.json"
    league.write_locked(dest,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files})
    return dest


def benchmark(job):
    if job[0]!="parent":
        assert job[0] in (PHYSICS,REPLY)
    driver=shared.experiments.previous.old.previous.onpolicy
    with patch.object(driver,"policy",policy):
        driver.benchmark(job)


def screen(jobs):
    driver=shared.experiments.previous.old.previous
    with patch.object(driver,"OUT",OUT),patch.object(driver,"version",version),patch.object(driver,"benchmark",benchmark):
        driver.screen(jobs)


def report():
    import sys
    assert all((RUN/f"{k}.status").read_text().strip()=="0" for k in ("lock","parity","games","select","screen"))
    result=data.read(OUT/"selection.json")
    weights=data.read(league.OUT/"weights.json")["weights"];cfg=data.read(OUT/"inputs.json")
    for refs in (cfg["hashes"],data.read(OUT/"games-lock.json"),data.read(OUT/"parity-lock.json")):
        assert all(league.v1.filehash(data.ROOT/p)==h for p,h in refs.items())
    for i,a in enumerate(ARMS):
        raw=[data.read(path(r,a)) for r in cfg["matrix"]]
        val=sum(w*np.mean([x["score"] for x in raw if x["op"]==op]) for op,w in weights.items())
        np.testing.assert_allclose(val,result["scores"][a],rtol=0,atol=1e-12)
    frozen=shared.experiments.official(sys.modules[__name__],result["selected"],weights)
    league.write_locked(OUT/"recount.json",dict(official=frozen,scores=result["scores"]))
    md=["# Where does the learned spread distribution change outcomes?","","Each player saw the same public data and searched the same eight worlds. Swapping the two diagonal profile tables reproduced 40 full-game control transcripts. Each row used 256 complete games, split across two independently seeded panels.","",
        "| Spreads in reply model | Spreads in simulated mechanics | First 128 | Second 128 | Pooled score | Change vs original, points [95%] |","|---|---|---:|---:|---:|---:|"]
    for i,(a,labels) in enumerate(zip(ARMS,(("Original","Original"),("Learned","Learned"),("Original","Learned"),("Learned","Original")),strict=True)):
        d=result["paired"].get(a+"/"+BASE)
        md.append(f"| {labels[0]} | {labels[1]} | {result['panels'][0][i]:.2%} | {result['panels'][1][i]:.2%} | {result['scores'][a]:.2%} | {shared.experiments.display(d) if d else 'Reference'} |")
    md+=["",f"The interaction between changing the reply input and changing the simulated world was {shared.experiments.display(result['interaction'])} points. The locked selection decision was {result['selected'] or 'no off-diagonal player advanced'}."]
    for key,z in frozen.items():
        md.append(f"The {key} score was {z['score']:.2%} on {z['games']} games.")
    md+=["","[Public forecast fit and validation-only diagnostic](../"+parent.NAME+"/README.md) · [Exact teams and submitted fours](../"+parent.player.NAME+"/teams.md) · [Factorial comparisons](selection.json) · [Protocol](protocol.md)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("lock","parity","games","select","screen","report"));p.add_argument("--jobs",type=int,default=30)
    arg=p.parse_args();data.init()
    if arg.stage in ("parity","games"):
        play(arg.stage,arg.jobs)
    elif arg.stage=="screen":
        screen(arg.jobs)
    else:
        {"lock":lock,"select":choose,"report":report}[arg.stage]()

