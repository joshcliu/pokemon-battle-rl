"""Compare separate and end-to-end training on paired native full games."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_coupled_shortlist_choice as study
import report_mb_belief_team_matrix as matrix_report

data,s,league,OUT,RUN,ARMS=study.data,study.s,study.league,study.OUT,study.RUN,study.ARMS
source=study.source
compare=study.prior.conservative.compare


def policy(seed,arm,own,foe,audit):
    ref=study.prior.fallen.study.policy(seed,study.BASE,own,foe,audit)
    if arm==study.BASE:return ref
    net=study.trained(seed,study.SEPARATE if arm==study.SHORT else arm)
    @torch.no_grad()
    def play(m,view,raw):
        decisions={}
        def choose(k,ob,v,ordinary,pairs):
            original=source.ORIGINAL(k,ob,v,ordinary,pairs)
            pool=source.pool(k,ob,v,ordinary,pairs,original)
            if pool is None:return original
            ids,z=pool
            commands=pairs[ids]
            phi=s.ei.mechanics(v,commands).astype(np.float32)
            options,x,start=study.packet(dict(pairs=commands.numpy(),phi=phi),z)
            subset=int(net.proposal(torch.from_numpy(x),torch.from_numpy(start)).argmax())
            a,b=study.SUBSETS[subset]
            decisions.update(commands=commands,options=options,subset=subset)
            audit["offers"]=audit.get("offers",0)+1
            audit["new_shortlists"]=audit.get("new_shortlists",0)+int(subset!=0)
            return [ids[a],ids[b]]
        searched=audit.get("searched",0)
        with patch.object(s.old,"proposals",choose):fallback=ref(m,view,raw)
        if not decisions or arm==study.SHORT or audit.get("searched",0)==searched:return fallback
        fallback_phi=s.ei.mechanics(view,torch.as_tensor(fallback).reshape(1,2))[0]
        x=study.option_features(decisions["options"],fallback_phi)
        subset=decisions["subset"]
        ix=int(net.choice(torch.from_numpy(x))[subset].argmax())
        audit["chooser_requests"]=audit.get("chooser_requests",0)+1
        if ix==0:return fallback
        candidate=decisions["commands"][study.SUBSETS[subset,ix-1]].tolist()
        audit["overrides"]=audit.get("overrides",0)+int(not np.array_equal(candidate,fallback))
        return candidate
    return play


def path(r,a):return RUN/"games"/a/f"{r['index']}-{r['direction']}.json"


def game(task):
    runner=s.old.exp.games
    with patch.object(runner,"RUN",RUN),patch.object(runner,"policy",policy):runner.game(task)


def games(control,jobs):
    refs=[OUT/"inputs.json",Path(__file__)]
    arms=ARMS[:1] if control else ARMS[1:]
    if not control:refs.extend(study.modelpath(k,a) for k in data.SEEDS for a in ARMS[2:])
    league.write_locked(OUT/("control-lock.json" if control else "game-lock.json"),{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    todo=[(r,a) for r in data.read(OUT/"inputs.json")["matrix"] for a in arms if not path(r,a).exists()]
    rng=np.random.default_rng(11924183);s.old.exp.pool(game,[todo[j] for j in rng.permutation(len(todo))],jobs)


def select():
    with patch.object(compare,"ARMS",ARMS),patch.object(compare,"OUT",OUT),patch.object(compare,"path",path):compare.select()


def version(arm,seed):
    files=[OUT/"game-lock.json",OUT/"selection.json",study.modelpath(seed,arm),study.prior.fallen.RUN/(study.BASE+".cjs")]
    dest=OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(dest,{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files});return dest


def benchmark(job):
    arm,t=job
    if arm=="parent":return s.old.base.labels.inc.ev.play(job)
    def factory(mode,k,own,foe,role,checkpoint=None):
        if role=="candidate":return policy(k,arm,own,foe,{})
        return data.context.ORIGINAL(mode,k,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):league.play(t)


def screen(jobs):
    panel=compare.panel
    with patch.object(panel,"OUT",OUT),patch.object(panel,"benchmark",benchmark),patch.object(panel,"version",version):panel.screen(jobs)
    selected=data.read(OUT/"selection.json")["selected"]
    if selected:
        e=panel.league_eval
        league.write_locked(OUT/"against-corrected.json",e.compare(e.label(study.BASE),e.label(selected),"screen",list(data.SEEDS)))


def report():
    assert all(int((RUN/f"{k}.status").read_text())==0 for k in ("lock","frames","fit","controls","games","select","screen"))
    r=data.read(OUT/"selection.json");v=data.read(OUT/"verified.json")
    labels=("Corrected search incumbent","Separate proposer, incumbent chooses","Separately trained heads","Jointly trained heads")
    def difference(d):
        lo,hi=d["interval"];return f"{100*d['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
    md=["# Does the proposer learn to offer moves the final policy can use?","",
        "The proposer keeps two of six PPO move pairs. The chooser keeps the resulting search decision or plays one of those two alternatives. Separate training holds the other head at its initial probability distribution while calculating each update. Joint training gives a shortlist credit for the actual learned chooser's expected win score. Both fit the same 128 boards with four common random draws per move. The PPO transformer and BC preview stayed frozen.","",
        "| Policy | Weighted full games | Paired change vs corrected search, points [95%] | Shortlists changed / requests | Physical final overrides / chooser requests |",
        "|---|---:|---:|---:|---:|"]
    for i,(a,label) in enumerate(zip(ARMS,labels,strict=True)):
        d=r["paired"].get(a+"/"+study.BASE)
        aud=[f["audit"][i] for f in r["fixtures"]]
        def count(key):return sum(x.get(key,0) for x in aud)
        md.append(f"| {label} | {r['scores'][a]:.2%} | {difference(d) if d else 'Reference'} | {count('new_shortlists')} / {count('offers')} | {count('overrides')} / {count('chooser_requests')} |")
    delta=r["paired"][study.JOINT+"/"+study.SEPARATE]
    md.extend(["",f"Coupling changed full-game score by {difference(delta)} points versus separate training. It improved {delta['improved']} results and worsened {delta['worsened']} on the identical fixtures.",
               "",f"Promoted to the frozen 640-game league: {r['selected'] or 'none'}."])
    if v["screen"]:md.append(f"Frozen score: {v['screen']['weighted_score']:.2%}.")
    if v["confirmation"]:md.append(f"Independent confirmation score: {v['confirmation']['weighted_score']:.2%}.")
    md+=["","[Exact teams and native fours](team-matrix.md) · [Prospective protocol](protocol.md) · [Paired outcomes](selection.json) · [Frozen verification](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    with patch.object(matrix_report.exp,"OUT",OUT):matrix_report.main()
    print("\n".join(md),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("controls","games","select","screen","report"));p.add_argument("--jobs",type=int,default=34)
    a=p.parse_args();data.init();RUN.mkdir(parents=True,exist_ok=True)
    if a.stage in ("controls","games"):games(a.stage=="controls",a.jobs)
    elif a.stage=="select":select()
    elif a.stage=="screen":screen(a.jobs)
    else:report()

