"""Test native-return policy improvement in full games with the frozen search budget."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import eval_mb_onpolicy_search_credit as onpolicy
import mb_executed_offer_distillation as study

s,data,league,OUT,RUN,ARMS=study.s,study.data,study.league,study.OUT,study.RUN,study.ARMS
compare=study.parent.prior.heads.compare


def policy(seed,arm,own,foe,audit):
    if arm==study.BASE:return study.parent.prior.policy(seed,arm,own,foe,audit)
    if arm==study.PG:
        ref=study.parent.Player(seed,arm,2,own,foe,audit)
        return lambda m,v,obs:ref.act(m,v,obs)[0]
    model=study.trained(arm,seed)
    ref=study.parent.Player(seed,study.PG,0,own,foe,audit)
    original=study.parent.options
    @torch.no_grad()
    def play(m,v,obs):
        def choose(k,view,pairs,ids,z):
            offers,x=original(k,view,pairs,ids,z)
            ex=study.content(k,view,obs,pairs,ids,offers,x) if arm==study.DEEP else dict(x=x)
            picked=int(model([ex])[0].argmax());audit["opportunities"]=audit.get("opportunities",0)+1
            audit["different"]=audit.get("different",0)+int(picked!=0)
            return [offers[picked],*(o for i,o in enumerate(offers) if i!=picked)],x
        with patch.object(study.parent,"options",choose):return ref.act(m,v,obs)[0]
    return play


def path(r,a):return RUN/"games"/a/f"{r['index']}-{r['direction']}.json"


def game(job):
    with patch.object(s.old.exp.games,"RUN",RUN),patch.object(s.old.exp.games,"policy",policy):s.old.exp.games.game(job)


def games(stage,jobs):
    arms={"baseline":ARMS[:1],"ppo":ARMS[1:2],"learners":ARMS[2:]}[stage]
    files=[OUT/"inputs.json",Path(__file__),Path(study.__file__)]
    for a in arms:
        if a==study.PG:files.extend(study.parent.parameter_path(a,k,2) for k in data.SEEDS)
        elif a in ARMS[2:]:files.extend(study.modelpath(a,k) for k in data.SEEDS)
    league.write_locked(OUT/(stage+"-lock.json"),{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files})
    todo=[(r,a) for r in data.read(OUT/"inputs.json")["matrix"] for a in arms if not path(r,a).exists()]
    rng=np.random.default_rng(691851);s.old.exp.pool(game,[todo[i] for i in rng.permutation(len(todo))],jobs)


def select():
    with patch.object(compare,"ARMS",ARMS),patch.object(compare,"OUT",OUT),patch.object(compare,"path",path):compare.select()


def version(arm,seed):
    fs=[OUT/"learners-lock.json",OUT/"selection.json",study.modelpath(arm,seed)]
    dest=OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(dest,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in fs});return dest


def benchmark(job):
    with patch.object(onpolicy,"policy",policy):onpolicy.benchmark(job)


def screen(jobs):
    panel=compare.panel
    with patch.object(panel,"OUT",OUT),patch.object(panel,"benchmark",benchmark),patch.object(panel,"version",version):panel.screen(jobs)
    a=data.read(OUT/"selection.json")["selected"]
    if a:
        e=panel.league_eval;d={"screen":e.compare(e.label(study.BASE),e.label(a),"screen",list(data.SEEDS))}
        if data.read(OUT/"verified.json")["confirmation"]:
            with patch.dict(league.PANELS,{"confirmation":(5,9)}):d["confirmation"]=e.compare(e.label(study.BASE),e.label(a),"confirmation",list(data.SEEDS))
        league.write_locked(OUT/"against-guided.json",d)


def report():
    assert all((RUN/f"{k}.status").read_text().strip()=="0" for k in ("lock","frames0","frames1","fit","baseline","ppo","learners","select","screen"))
    r=data.read(OUT/"selection.json");v=data.read(OUT/"verified.json")
    sizes=[data.read(OUT/"models"/f"{study.DEEP}-{seed}.json")["boards"] for seed in data.SEEDS]
    def diff(d):return f"{100*d['delta']:+.2f} [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}]"
    md=["# Can the transformer learn a better proposal from executed terminal returns?","",
        f"The public and transformer policies used the same {sum(sizes)} restored training boards ({', '.join(map(str,sizes))} by seed), physical final orders and common-random outcomes. The two policies differ in whether the final transformer block and its joint-action head received gradients. Their test games use the same native preview, eight candidates, eight worlds and three turns.","",
        "| Player | Full-game score | Change vs original, points [paired 95%] | Changed shortlists / eligible requests |","|---|---:|---:|---:|"]
    labels=("Previously confirmed joint proposer","On-policy paired PPO","Public features with regularized improvement","Public features and fine-tuned transformer")
    for i,(a,title) in enumerate(zip(ARMS,labels,strict=True)):
        d=r["paired"].get(a+"/"+study.BASE);audit=[f["audit"][i] for f in r["fixtures"]]
        frac=f"{sum(z.get('different',0) for z in audit)} / {sum(z.get('opportunities',0) for z in audit)}" if i>=2 else "—"
        md.append(f"| {title} | {r['scores'][a]:.2%} | {diff(d) if d else 'Reference'} | {frac} |")
    md+=["",f"Fine-tuning the transformer changed full-game score by {diff(r['paired'][study.DEEP+'/'+study.PUBLIC])} points against the public-only learner. The promotion decision was {r['selected'] or 'no learner advanced'}."]
    for panel in ("screen","confirmation"):
        if v[panel]:md.append(f"{panel.capitalize()} score over {v[panel]['games']:,} games was {v[panel]['weighted_score']:.2%}.")
    md+=["","[Protocol](protocol.md) · [All teams and native lineups](team-matrix.md) · [Every paired outcome](selection.json) · [On-policy source games](../"+study.parent.NAME+"/teams.md)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n");print("\n".join(md),flush=True)
    matrix=study.parent.prior.heads.matrix_report
    with patch.object(matrix.exp,"OUT",OUT):matrix.main()


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("baseline","ppo","learners","select","screen","report"));p.add_argument("--jobs",type=int,default=40)
    a=p.parse_args();data.init()
    if a.stage in ("baseline","ppo","learners"):games(a.stage,a.jobs)
    elif a.stage=="select":select()
    elif a.stage=="screen":screen(a.jobs)
    else:report()

