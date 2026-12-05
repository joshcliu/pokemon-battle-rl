"""Verify physical-order PPO on fresh reciprocal matchups from native preview."""
import argparse
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

import mb_physical_joint_ppo as study
import eval_mb_staged_joint_credit as prior

OUT,RUN,ARMS=study.OUT,study.RUN,study.ARMS
data,league,s,c,j=study.data,study.league,study.s,study.c,study.j
ev=prior.ev
TITLES=("Original search","Route-level joint PPO","Physical-order joint PPO")


def path(r,arm):return RUN/"games"/arm/f"{r['index']}-{r['direction']}.json"


def game(job):
    runner=s.old.exp.games
    with patch.object(runner,"RUN",RUN),patch.object(runner,"policy",study.policy):runner.game(job)


def games(controls,jobs):
    matrix=data.read(OUT/"inputs.json")["matrix"]
    arms=ARMS[:1] if controls else ARMS[1:]
    refs=[Path(__file__),Path(study.__file__),OUT/"inputs.json"]
    if not controls:refs.extend(OUT/(a+".json") for a in arms)
    league.write_locked(OUT/("control-lock.json" if controls else "games-lock.json"),j.manifest(refs))
    todo=[(r,a) for r in matrix for a in arms if not path(r,a).exists()]
    rng=np.random.default_rng(8234129)
    s.old.exp.pool(game,[todo[i] for i in rng.permutation(len(todo))],jobs)


def held():
    rows=[]
    for r in data.read(c.OUT/"held-boards.json"):
        i=r["index"];chosen=[];gains=np.zeros(3)
        if r["eligible"]:
            board=data.load_gzip(j.rootpath(i))
            q=j.payoff(i).mean(0);x=np.concatenate((board["public"],board["latent"]),axis=-1)
            chosen.append(board["actions"][0][0])
            for h,arm in enumerate(ARMS[1:],1):
                a,b=study.head(arm)
                menu=study.staged.proposal_choice(board["p"],a)
                k=study.choice(x[menu],board["prior"][menu],b)
                gains[h]=q[menu,k]-q[0,0];chosen.append(board["actions"][menu][k])
        rows.append(dict(r,choices=chosen,gain=gains.tolist()))
    weights=data.read(league.OUT/"weights.json")["weights"]
    estimate=np.zeros(3);boot=np.zeros((16000,3));rng=np.random.default_rng(652001)
    for op,w in weights.items():
        x=np.array([r["gain"] for r in rows if r["op"]==op]);estimate+=w*x.mean(0)
        boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    effects={arm:dict(delta=estimate[h],interval=np.quantile(boot[:,h],[.025,.975]).tolist()) for h,arm in enumerate(ARMS)}
    league.write_locked(OUT/"held.json",dict(effects=effects,rows=rows))


def select():
    cfg=data.read(OUT/"inputs.json");rows=[]
    for r in cfg["matrix"]:
        g=[data.read(path(r,a)) for a in ARMS]
        assert all(all(v[k]==x for k,x in r.items()) and v["lineup"]==g[0]["lineup"] and v["opp_lineup"]==g[0]["opp_lineup"] for v in g)
        rows.append(dict(**r,lineup=g[0]["lineup"],opp_lineup=g[0]["opp_lineup"],scores=[v["score"] for v in g],
                         audits=[v["audit"] for v in g],digests=[v["digest"] for v in g]))
    result=ev.statistics(rows,ARMS,data.read(league.OUT/"weights.json")["weights"])
    z=result["scores"];a,b,cand=ARMS;panels=np.array(result["panels"])
    ok=(z[cand]>z[b]+1e-12 and z[cand]>=z[a]+.01-1e-12 and np.all(panels[:,2]>=panels[:,0]-1e-12)
        and data.read(OUT/"held.json")["effects"][cand]["delta"]>0)
    result["selected"]=cand if ok else None
    league.write_locked(OUT/"selection.json",result)


def version(arm,k):
    f=OUT/"versions"/f"{arm}-{k}.json"
    league.write_locked(f,j.manifest([OUT/"selection.json",OUT/"games-lock.json",OUT/"inputs.json",OUT/(arm+".json"),OUT/"held.json"]))
    return f


def benchmark(job):
    module=ev.previous.old.previous.onpolicy
    with patch.object(module,"policy",study.policy):module.benchmark(job)


def screen(jobs):
    driver=ev.previous.old.previous
    with patch.object(driver,"OUT",OUT),patch.object(driver,"version",version),patch.object(driver,"benchmark",benchmark):driver.screen(jobs)


def report():
    for k in ("lock","fit","held-test","controls","games","select","screen"):
        assert (RUN/(k+".status")).read_text().strip()=="0"
    cfg=data.read(OUT/"inputs.json");r=data.read(OUT/"selection.json");h=data.read(OUT/"held.json")
    for manifest in (cfg["hashes"],data.read(OUT/"control-lock.json"),data.read(OUT/"games-lock.json")):
        assert all(league.v1.filehash(data.ROOT/f)==sha for f,sha in manifest.items())
    weights=data.read(league.OUT/"weights.json")["weights"]
    for k,a in enumerate(ARMS):
        ds=[data.read(path(row,a)) for row in cfg["matrix"]]
        assert all(v["score"]==row["scores"][k] and v["digest"]==row["digests"][k] for v,row in zip(ds,r["fixtures"],strict=True))
        np.testing.assert_allclose(sum(w*np.mean([v["score"] for v in ds if v["op"]==op]) for op,w in weights.items()),r["scores"][a],rtol=0,atol=1e-12)
    official=ev.official(sys.modules[__name__],r["selected"],weights)
    league.write_locked(OUT/"recount.json",dict(scores=r["scores"],official=official))
    mod=prior.prior;direct=data.read
    with patch.object(mod,"OUT",OUT),patch.object(data,"read",side_effect=lambda f:direct(c.OUT/"training-boards.json" if f==OUT/"training-boards.json" else f)):
        mod.team_matrix(cfg,h,r)
    train=data.read(OUT/"fit.json")
    md=["# Joint PPO on the probability of each physical battle order","",
        "The route control clips changes in the probability of selecting a particular shortlist and then an order from it. The treatment first sums the probabilities of all routes that submit the same battle order. Both update the two heads together from the same four paired terminal draws per physical order on 512 fitting boards. The frozen PPO backbones and search budget are identical. The expected-return gradients agreed at initialization, and transferring mass between equivalent routes preserved the physical-order objective.","",
        "| Player | Diagnostic single-turn gain, points [95%] | First 128 | Second 128 | Pooled | Change vs ordinary search, points [95%] | Shortlist changes / requests | Final overrides / offers |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k,a in enumerate(ARMS):
        tot=lambda field:sum(row["audits"][k].get(field,0) for row in r["fixtures"])
        z=r["paired"].get(a+"/"+ARMS[0])
        md.append(f"| {TITLES[k]} | {ev.display(h['effects'][a])} | {r['panels'][0][k]:.2%} | {r['panels'][1][k]:.2%} | {r['scores'][a]:.2%} | {ev.display(z) if z else 'Reference'} | {tot('proposal_changes')} / {tot('offers')} | {tot('chooser_changes')} / {tot('chooser_offers')} |")
    md+=["",f"Physical versus route clipping changed the full-game score by {ev.display(r['paired'][ARMS[2]+'/'+ARMS[1]])} points. Their complete transcripts differed on {sum(v['digests'][2]!=v['digests'][1] for v in r['fixtures'])} of 256 matched games. On the reused 80 single-turn positions, their physical choices differed on {sum(v['eligible'] and v['choices'][1]!=v['choices'][2] for v in h['rows'])}. Full-game evaluation used a fresh set of 128 reciprocal pairs.","",
         f"The registered promotion decision was **{r['selected'] or 'no candidate advanced'}**.","","| Opponent | Original | Route PPO | Physical PPO |","|---|---:|---:|---:|"]
    for op,z in r["by_opponent"].items():md.append("| "+op+" | "+" | ".join(f"{v:.2%}" for v in np.mean(z,axis=0))+" |")
    for name,z in official.items():md+=["",f"The {name} result was {z['score']:.2%} on {z['games']:,} frozen games. [Official fixtures]({name}-team-matrix.md)"]
    md+=["","[Registered training objective](protocol.md) · [Matched teams and submitted fours](teams.md) · [Paired scores](selection.json) · [Training divergence and invariance checks](fit.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n");print("\n".join(md),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("controls","games","held","select","screen","report"));ap.add_argument("--jobs",type=int,default=32)
    a=ap.parse_args();data.init()
    if a.stage in ("games","controls"):games(a.stage=="controls",a.jobs)
    elif a.stage=="screen":screen(a.jobs)
    else:{"held":held,"select":select,"report":report}[a.stage]()

