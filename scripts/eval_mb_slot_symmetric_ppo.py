"""Compare active-slot coordinate averaging with the incumbent in complete matched games."""
import argparse
from pathlib import Path
from unittest.mock import patch
import numpy as np

import mb_slot_symmetric_ppo as s
import eval_mb_competitive_final_ppo as panel

data,league,OUT,RUN,ARMS=s.data,s.league,s.OUT,s.RUN,s.ARMS


def path(r,arm):
    return panel.RUN.parent/panel.s.NAME/"games"/arm/f"{r['index']}-{r['direction']}.json" if arm==s.BASE else RUN/"games"/arm/f"{r['index']}-{r['direction']}.json"


def game(job):
    with patch.object(s.s.old.exp.games,"RUN",RUN),patch.object(s.s.old.exp.games,"policy",s.policy):
        s.s.old.exp.games.game(job)


def play(jobs):
    refs=[Path(__file__),Path(s.__file__),OUT/"inputs.json",OUT/"identity.json",s.s.OUT/"baseline-lock-v2.json"]
    league.write_locked(OUT/"game-lock.json",{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    matrix=data.read(OUT/"inputs.json")["matrix"]
    tasks=[(r,a) for r in matrix for a in ARMS[1:] if not path(r,a).exists()]
    rng=np.random.default_rng(848257)
    s.s.old.exp.pool(game,[tasks[i] for i in rng.permutation(len(tasks))],jobs)


def select():
    with patch.object(panel,"OUT",OUT),patch.object(panel,"ARMS",ARMS),patch.object(panel,"path",path):
        panel.select()


def version(a,seed):
    files=[OUT/"game-lock.json",OUT/"selection.json",s.s.old.OUT/"versions"/f"{s.BASE}-{seed}.json"]
    dest=OUT/"versions"/f"{a}-{seed}.json"
    league.write_locked(dest,{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files})
    return dest


def benchmark(job):
    a,t=job
    if a=="parent":return s.s.old.base.labels.inc.ev.play(job)
    def factory(mode,seed,own,foe,role,checkpoint=None):
        if role=="candidate":return s.policy(seed,a,own,foe,{})
        return data.context.ORIGINAL(mode,seed,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):league.play(t)


def screen(jobs):
    with patch.object(panel,"OUT",OUT),patch.object(panel,"version",version),patch.object(panel,"benchmark",benchmark):
        panel.screen(jobs)


def report():
    states={k:int((RUN/f"{k}.status").read_text()) for k in ("identity","games","select","screen")}
    assert not any(states.values())
    sel=data.read(OUT/"selection.json")
    ver=data.read(OUT/"verified.json")
    audit=data.read(OUT/"identity.json")
    md=["# Averaging PPO across active-slot coordinates","",
        f"On {len(audit)} fitting-roster positions we mapped the four equivalent coordinate systems back to the native legal joint commands. All eligible positions passed round-trip action checks, native coordinate parity, and normalization. We then tested the same weights and simulator budget over 128 full games for each player.","",
        "| Use of coordinate averaging | Weighted selection score | Paired change vs incumbent, points [95%] | Fitting audits with different shortlist / eligible |",
        "|---|---:|---:|---:|"]
    for i,(a,title) in enumerate(zip(ARMS,("None","Two outside PPO proposals","Protected six and outside two"),strict=True)):
        delta=count="Reference"
        if i:
            v=sel["paired"][a+"/"+s.BASE]
            lo,hi=v["interval"]
            delta=f"{100*v['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
            r=[x["results"][a]["audit"] for x in audit]
            count=f"{sum(y.get('changed_proposals',0) for y in r)} / {sum(y.get('eligible',0) for y in r)}"
        md.append(f"| {title} | {sel['scores'][a]:.2%} | {delta} | {count} |")
    if ver["screen"]:
        r=ver["screen"]
        c=data.read(OUT/"against-current.json")
        lo,hi=c["paired_95_ci"]
        md+=["",f"The promoted player scored {r['weighted_score']:.2%} on 640 frozen league games. Its paired change vs the 65.94% incumbent was {100*c['weighted_delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]."]
    else:md+=["","Neither variant reached the one-point full-game promotion threshold."]
    if ver["confirmation"]:md+=["",f"The independent 1,280-game confirmation scored {ver['confirmation']['weighted_score']:.2%}."]
    md+=["","[Protocol](protocol.md) · [Native coordinate checks](identity.json) · [Exact team pairs, native fours and results](selection.json) · [Roster key](../sketch5-mb-competitive-final-ppo/team-matrix.md) · [Frozen league verification](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    league.write_locked(OUT/"audit.json",states)
    print("\n".join(md[:11]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("games","select","screen","report"))
    p.add_argument("--jobs",type=int,default=26)
    a=p.parse_args()
    data.init()
    if a.stage=="games":play(a.jobs)
    elif a.stage=="select":select()
    elif a.stage=="screen":screen(a.jobs)
    else:report()

