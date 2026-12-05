"""Retest each learned proposer alone and limit final policy changes using existing search values."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import mb_joint_proposal_width as width

heads=width.heads
study=heads.study
data,s,league=width.data,width.s,width.league
NAME="sketch5-mb-search-guided-heads"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
BASE,SEP,JOINT,GUARD=study.BASE,"replicatedseparateproposer","jointproposerwithsearch","searchguardedjointheads"
ARMS=(BASE,SEP,JOINT,GUARD)


def lock():
    pool=data.read(s.OUT/"inputs.json")["validation_teams"]
    groups=[data.fixture_bank(),s.old.base.matrix(),s.old.matrix(),s.prior.fresh_matrix(),
            data.read(width.source.parent.OUT/"native-order-lock.json")["matrix"]]
    for out in (width.OUT,heads.OUT,width.source.OUT,study.prior.OUT,study.prior.fallen.OUT,study.prior.conservative.OUT,
                width.source.incumbent.study.OUT,s.OUT,width.source.recent.OUT):
        doc=data.read(out/"inputs.json");groups.extend(doc[k] for k in ("matrix","cases") if k in doc)
    used={tuple(sorted((r["own"],r["foe"]))) for group in groups for r in group}
    prev=data.read(heads.OUT/"inputs.json")["matrix"]
    rng=np.random.default_rng(528872612);matrix=[]
    for i in range(64):
        for _ in range(100000):
            a,b=rng.choice(pool,2,replace=False).tolist();pair=tuple(sorted((a,b)))
            if pair not in used:break
        else:raise ValueError("no fresh validation roster pairs")
        used.add(pair)
        for d,(own,foe) in enumerate(((a,b),(b,a))):
            matrix.append(dict(prev[2*i+d],own=own,foe=foe,sim=1901370000+37*i+d))
    refs=[Path(__file__),OUT/"protocol.md",heads.OUT/"selection.json",width.OUT/"inputs.json",Path(heads.__file__),
          *[study.modelpath(seed,arm) for seed in data.SEEDS for arm in (study.SEPARATE,study.JOINT)]]
    league.write_locked(OUT/"inputs.json",dict(matrix=matrix,hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs}))


def policy(seed,arm,own,foe,audit):
    if arm==BASE:return heads.policy(seed,BASE,own,foe,audit)
    if arm==SEP:return heads.policy(seed,study.SHORT,own,foe,audit)
    if arm==JOINT:
        model=study.trained(seed,study.JOINT)
        with patch.object(study,"trained",lambda k,a:model):return heads.policy(seed,study.SHORT,own,foe,audit)
    assert arm==GUARD
    saved={}
    origin=study.prior.fallen.study.policy
    native=width.source.incumbent.study.parent
    plan=native.NATIVE_PLAN
    def capture_player(*args):
        ref=origin(*args)
        def play(*args):
            a=ref(*args);saved["fallback"]=np.asarray(a).tolist();return a
        return play
    def capture_plan(*args):
        result=plan(*args)
        if result["ids"] is not None:
            saved["win"]={tuple(result["pairs"][i].tolist()):float(z) for i,z in zip(result["ids"],result["values"],strict=True)}
            assert all(-1e-7<=q<=1+1e-7 for q in saved["win"].values())
        return result
    with patch.object(study.prior.fallen.study,"policy",capture_player):
        ref=heads.policy(seed,study.JOINT,own,foe,audit)
    def play(*args):
        saved.clear()
        with patch.object(native,"NATIVE_PLAN",capture_plan):choice=ref(*args)
        fallback=saved["fallback"]
        if np.array_equal(choice,fallback):return fallback
        audit["attempted"]=audit.get("attempted",0)+1
        win=saved.get("win",{});a,b=tuple(choice),tuple(fallback)
        if a in win and b in win and win[a]+.01>=win[b]:
            audit["accepted"]=audit.get("accepted",0)+1
            return choice
        return fallback
    return play


def path(r,arm):return RUN/"games"/arm/f"{r['index']}-{r['direction']}.json"


def game(task):
    with patch.object(s.old.exp.games,"RUN",RUN),patch.object(s.old.exp.games,"policy",policy):s.old.exp.games.game(task)


def games(jobs):
    matrix=data.read(OUT/"inputs.json")["matrix"]
    todo=[(r,a) for r in matrix for a in ARMS if not path(r,a).exists()]
    rng=np.random.default_rng(516211);s.old.exp.pool(game,[todo[j] for j in rng.permutation(len(todo))],jobs)


def select():
    ev=width.coverage
    with patch.object(ev,"ARMS",ARMS),patch.object(ev,"OUT",OUT),patch.object(ev,"path",path):ev.select()


def version(arm,seed):
    model=study.SEPARATE if arm==SEP else study.JOINT
    refs=[OUT/"inputs.json",OUT/"selection.json",study.modelpath(seed,model),study.prior.fallen.RUN/(BASE+".cjs")]
    dest=OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(dest,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs});return dest


def benchmark(job):
    arm,fixture=job
    if arm=="parent":return s.old.base.labels.inc.ev.play(job)
    def player(mode,k,own,foe,role,checkpoint=None):
        if role=="candidate":return policy(k,arm,own,foe,{})
        return data.context.ORIGINAL(mode,k,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",player):league.play(fixture)


def screen(jobs):
    panel=heads.compare.panel
    with patch.object(panel,"OUT",OUT),patch.object(panel,"benchmark",benchmark),patch.object(panel,"version",version):panel.screen(jobs)
    arm=data.read(OUT/"selection.json")["selected"]
    if arm:
        e=panel.league_eval;league.write_locked(OUT/"against-corrected.json",e.compare(e.label(BASE),e.label(arm),"screen",list(data.SEEDS)))


def report():
    assert all(int((RUN/f"{k}.status").read_text())==0 for k in ("lock","games","select","screen"))
    r=data.read(OUT/"selection.json");v=data.read(OUT/"verified.json")
    labels=("Corrected incumbent","Separate proposer, search chooses","Joint proposer, search chooses","Joint proposer with search-constrained chooser")
    def diff(d):
        lo,hi=d["interval"];return f"{100*d['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
    md=["# How much final authority should the learned heads get?","",
        "Four fixed players each completed 128 native games on 64 new reciprocal team pairs. The same reviewed transformer checkpoints supplied the initial move prior. Both proposal heads were frozen before this replication.","",
        "| Player | Weighted score | Paired change vs incumbent, points [95%] |","|---|---:|---:|"]
    for arm,label in zip(ARMS,labels,strict=True):
        d=r["paired"].get(arm+"/"+BASE)
        md.append(f"| {label} | {r['scores'][arm]:.2%} | {diff(d) if d else 'Reference'} |")
    audit=[f["audits"][3] for f in r["fixtures"]]
    md+=["",f"With search choosing the final move, joint versus separate training changed score by {diff(r['paired'][JOINT+'/'+SEP])} points. Allowing the constrained chooser to act changed score by {diff(r['paired'][GUARD+'/'+JOINT])} points relative to the same jointly trained proposer. Search accepted {sum(a.get('accepted',0) for a in audit)} of {sum(a.get('attempted',0) for a in audit)} attempted physical changes.",
         "",f"Selected for the frozen league: {r['selected'] or 'none'}."]
    if v["screen"]:md.append(f"Frozen score over 640 games: {v['screen']['weighted_score']:.2%}.")
    if v["confirmation"]:md.append(f"Separate score over 1,280 games: {v['confirmation']['weighted_score']:.2%}.")
    md+=["","[Each roster and native four](team-matrix.md) · [Paired results](selection.json) · [Protocol](protocol.md)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    with patch.object(heads.matrix_report.exp,"OUT",OUT):heads.matrix_report.main()
    print("\n".join(md),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("lock","games","select","screen","report"));p.add_argument("--jobs",type=int,default=40)
    a=p.parse_args();data.init();RUN.mkdir(parents=True,exist_ok=True)
    if a.stage=="lock":lock()
    elif a.stage=="games":games(a.jobs)
    elif a.stage=="select":select()
    elif a.stage=="screen":screen(a.jobs)
    else:report()

