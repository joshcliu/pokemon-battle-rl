"""Cross independently selected PPO proposals with corrected knockout memory."""
import argparse
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np

import eval_mb_pessimistic_proposals as conservative
import eval_mb_fallen_allies as fallen
from report_mb_belief_team_matrix import names

old=conservative.parent
s,data,league=old.s,old.data,old.league
NAME="sketch5-mb-fallen-ppo-proposals"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
BASE,COUNTER,PROPOSE,COMBINED=old.BASE,fallen.study.STATE,"selectedchallengerproposals","fallenchallengerproposals"
ARMS=(BASE,COUNTER,PROPOSE,COMBINED)


def lock():
    src=data.read(old.OUT/"inputs.json");pool=data.read(s.OUT/"inputs.json")["validation_teams"]
    groups=[src["cases"],src["matrix"],data.read(conservative.OUT/"inputs.json")["matrix"],
            data.read(fallen.OUT/"inputs.json")["matrix"],data.read(old.recent.OUT/"inputs.json")["matrix"],
            data.read(old.incumbent.study.OUT/"inputs.json")["matrix"],data.read(old.incumbent.study.OUT/"inputs.json")["cases"],
            data.read(old.parent.OUT/"native-order-lock.json")["matrix"],data.fixture_bank(),s.old.base.matrix(),s.old.matrix(),s.prior.fresh_matrix()]
    used={tuple(sorted((r["own"],r["foe"]))) for g in groups for r in g}
    rng=np.random.default_rng(45852993);matrix=[]
    for i in range(64):
        for _ in range(100000):
            a,b=rng.choice(pool,2,replace=False).tolist();pair=tuple(sorted((a,b)))
            if pair not in used:break
        else:raise ValueError("No more unique full-game fixtures")
        used.add(pair)
        for d,(own,foe) in enumerate(((a,b),(b,a))):
            matrix.append(dict(src["matrix"][2*i+d],own=own,foe=foe,sim=1861830000+37*i+d))
    refs=[Path(__file__),OUT/"protocol.md",old.OUT/"inputs.json",conservative.OUT/"inputs.json",
          fallen.OUT/"verified.json",fallen.RUN/(COUNTER+".cjs"),old.incumbent.study.OUT/"game-lock.json"]
    league.write_locked(OUT/"inputs.json",dict(matrix=matrix,hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs}))


def choose():
    main=data.read(old.OUT/"selection.json");second=data.read(conservative.OUT/"selection.json")
    order=[old.COVER,old.MEAN,old.DIVERSE,conservative.study.MEAN,conservative.study.LOW]
    scores={}
    for a in order:
        ds=[d["paired"][a+"/"+BASE]["delta"] for d in (main,second) if a in d["scores"]]
        scores[a]=float(np.mean(ds))
    pick=max(order,key=scores.get)
    refs=[old.OUT/"selection.json",conservative.OUT/"selection.json",OUT/"inputs.json"]
    league.write_locked(OUT/"proposer.json",dict(selected=pick,advantages=scores,hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs}))
    print("Selected proposer",pick,scores,flush=True)


@lru_cache(maxsize=1)
def winner():return data.read(OUT/"proposer.json")["selected"]


def policy(seed,arm,own,foe,audit):
    if arm in ARMS[:2]:return fallen.study.policy(seed,arm,own,foe,audit)
    a=winner()
    make=conservative.policy if a in conservative.ARMS[2:] else fallen.prior.policy
    if arm==PROPOSE:return make(seed,a,own,foe,audit)
    calls=[]
    def backend(label):
        assert label=="modalreply"
        calls.append(label)
        return fallen.study.backend(COUNTER)
    with patch.object(fallen.study.decoder,"backend",backend):p=make(seed,a,own,foe,audit)
    assert calls==["modalreply"]
    return p


def path(r,arm):return RUN/"games"/arm/f"{r['index']}-{r['direction']}.json"


def game(task):
    runner=s.old.exp.games
    with patch.object(runner,"RUN",RUN),patch.object(runner,"policy",policy):runner.game(task)


def games(control,jobs):
    rows=data.read(OUT/"inputs.json")["matrix"]
    arms=ARMS[:2] if control else ARMS[2:]
    refs=[OUT/"inputs.json",Path(__file__)]
    if not control:refs+=[OUT/"proposer.json",old.OUT/"game-lock.json",conservative.OUT/"game-lock.json"]
    league.write_locked(OUT/("control-lock.json" if control else "game-lock.json"),{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    todo=[(r,a) for r in rows for a in arms if not path(r,a).exists()]
    rng=np.random.default_rng(1195284);s.old.exp.pool(game,[todo[j] for j in rng.permutation(len(todo))],jobs)


def select():
    # The shared four-arm evaluator handles matching, pair-level resampling and all arm contrasts.
    # Store the preliminary general-rule output separately before applying this factorial's locked rule.
    diagnostics=OUT/"contrasts";diagnostics.mkdir(exist_ok=True)
    league.write_locked(diagnostics/"inputs.json",data.read(OUT/"inputs.json"))
    compare=conservative.compare
    with patch.object(compare,"ARMS",ARMS),patch.object(compare,"OUT",diagnostics),patch.object(compare,"path",path):compare.select()
    result=data.read(diagnostics/"selection.json");rates=result["scores"]
    result["selected"]=COMBINED if rates[COMBINED]>=max(rates[COUNTER],rates[PROPOSE])+.01-1e-12 else None
    result["proposer"]=winner()
    league.write_locked(OUT/"selection.json",result)
    print(result["scores"],result["selected"],flush=True)


def version(arm,seed):
    files=[OUT/"game-lock.json",OUT/"selection.json",OUT/"proposer.json",fallen.RUN/(COUNTER+".cjs")]
    dest=OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(dest,{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files});return dest


def benchmark(job):
    arm,t=job
    if arm=="parent":return s.old.base.labels.inc.ev.play(job)
    def factory(mode,seed,own,foe,role,checkpoint=None):
        if role=="candidate":return policy(seed,arm,own,foe,{})
        return data.context.ORIGINAL(mode,seed,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):league.play(t)


def screen(jobs):
    panel=conservative.compare.panel
    with patch.object(panel,"OUT",OUT),patch.object(panel,"benchmark",benchmark),patch.object(panel,"version",version):panel.screen(jobs)
    arm=data.read(OUT/"selection.json")["selected"]
    if arm:
        e=panel.league_eval
        league.write_locked(OUT/"against-counter.json",e.compare(e.label(COUNTER),e.label(arm),"screen",list(data.SEEDS)))


def report():
    assert all(int((RUN/(k+".status")).read_text())==0 for k in ("lock","choose","controls","games","select","screen"))
    r=data.read(OUT/"selection.json");v=data.read(OUT/"verified.json")
    md=["# Combining a PPO shortlist with a corrected search world","",
        f"The independent selection panels chose {winner()}. All four combinations played the same 128 new full games. The first two used the original PPO proposal slots. The last two used the selected alternative under the same simulation budget.","",
        "| Policy | Weighted full-game score | Change vs 69.60% corrected world, points [paired 95%] |","|---|---:|---:|"]
    for i,(a,title) in enumerate(zip(ARMS,("Original selector","Corrected world","Selected PPO proposals","Corrected world and selected PPO proposals"),strict=True)):
        diff="—"
        if i>=2:
            d=r["paired"][a+"/"+COUNTER];lo,hi=d["interval"];diff=f"{100*d['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
        md.append(f"| {title} | {r['scores'][a]:.2%} | {diff} |")
    md+=["",f"Combined policy promoted: {bool(r['selected'])}.",
         f"Frozen 640 score: {v['screen']['weighted_score']:.2%}." if v["screen"] else "",
         f"Independent 1,280 score: {v['confirmation']['weighted_score']:.2%}." if v["confirmation"] else "",
         "","[Protocol](protocol.md) · [Proposer selection](proposer.json) · [Full paired games](selection.json) · [Exact team matrix](team-matrix.md) · [League verification](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    table=["# Exact teams for the combined test","","Each player used the recorded native four, with leads in the first two slots.","",
           "| Model seed | Opponent | Our six | Their six | Our four | Their four | Seat | Battle seed |","|---|---|---|---|---|---|---|---|"]
    for f in r["fixtures"]:table.append(f"| {f['seed']} | {f['op']} | {Path(f['own']).stem} | {Path(f['foe']).stem} | {f['lineup']} | {f['opp_lineup']} | {f['seat']} | {f['sim']} |")
    table+=["","| Roster | 1 | 2 | 3 | 4 | 5 | 6 |","|---|---|---|---|---|---|---|"]
    for t in sorted({r[k] for r in r["fixtures"] for k in ("own","foe")}):table.append("| "+" | ".join([Path(t).stem,*names(t)])+" |")
    (OUT/"team-matrix.md").write_text("\n".join(table)+"\n");print("\n".join(md),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("lock","choose","controls","games","select","screen","report"));p.add_argument("--jobs",type=int,default=32)
    a=p.parse_args();data.init();RUN.mkdir(parents=True,exist_ok=True)
    if a.stage=="lock":lock()
    elif a.stage=="choose":choose()
    elif a.stage in ("controls","games"):games(a.stage=="controls",a.jobs)
    elif a.stage=="select":select()
    elif a.stage=="screen":screen(a.jobs)
    else:report()

