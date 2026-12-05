"""Test greedy and pessimistic shortlist values on new full games."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import eval_mb_actor_first_joint_ppo as compare
import eval_mb_champion_proposal_coverage as prior
import mb_pessimistic_proposals as study
from report_mb_belief_team_matrix import names

s,data,league,OUT,RUN,ARMS=study.s,study.data,study.league,study.OUT,study.RUN,study.ARMS
parent=study.parent


def policy(seed,arm,own,foe,audit):
    if arm in ARMS[:2]:return prior.policy(seed,arm,own,foe,audit)
    reference=parent.incumbent.policy(seed,parent.BASE,own,foe,audit)
    def act(m,v,raw):
        packet={}
        def choose(k,ob,view,ids,pairs):
            old=parent.ORIGINAL(k,ob,view,ids,pairs)
            pool=parent.pool(k,ob,view,ids,pairs,old)
            if pool is None:return old
            candidates,z=pool
            frame=s.actor.frame(k,{name:x[0].numpy() for name,x in ob.items()},view,only=pairs[candidates].tolist())
            pick=study.predict(frame,z,k,arm)
            new=[candidates[i] for i in study.fit.SUBSETS[pick]]
            packet.update(old={tuple(a) for a in pairs[old[:2]].tolist()},new={tuple(a) for a in pairs[new].tolist()})
            return new
        with patch.object(s.old,"proposals",choose):result=reference(m,v,raw)
        if packet:
            audit["proposal_offers"]=audit.get("proposal_offers",0)+1
            audit["proposal_set_changed"]=audit.get("proposal_set_changed",0)+int(packet["new"]!=packet["old"])
            audit["new_outsiders_played"]=audit.get("new_outsiders_played",0)+int(tuple(np.asarray(result).tolist()) in packet["new"]-packet["old"])
        return result
    return act


def path(r,arm):return RUN/"games"/arm/f"{r['index']}-{r['direction']}.json"


def game(task):
    runner=s.old.exp.games
    with patch.object(runner,"RUN",RUN),patch.object(runner,"policy",policy):runner.game(task)


def games(control,jobs):
    arms=ARMS[:1] if control else ARMS[1:]
    refs=[Path(__file__),OUT/"inputs.json"]
    if not control:refs.extend([*[OUT/"models"/f"{k}.json" for k in data.SEEDS],*[study.fit.path(parent.COVER,k) for k in data.SEEDS]])
    league.write_locked(OUT/("control-lock.json" if control else "game-lock.json"),{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    tasks=[(r,a) for r in data.read(OUT/"inputs.json")["matrix"] for a in arms if not path(r,a).exists()]
    rng=np.random.default_rng(123731);s.old.exp.pool(game,[tasks[j] for j in rng.permutation(len(tasks))],jobs)


def select():
    with patch.object(compare,"OUT",OUT),patch.object(compare,"path",path),patch.object(compare,"ARMS",ARMS):compare.select()


def version(arm,seed):
    paths=[OUT/"game-lock.json",OUT/"selection.json",OUT/"models"/f"{seed}.json"]
    dest=OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(dest,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in paths});return dest


def benchmark(job):
    arm,t=job
    if arm=="parent":return s.old.base.labels.inc.ev.play(job)
    def factory(mode,seed,own,foe,role,checkpoint=None):
        if role=="candidate":return policy(seed,arm,own,foe,{})
        return data.context.ORIGINAL(mode,seed,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):league.play(t)


def screen(jobs):
    panel=compare.panel
    with patch.object(panel,"OUT",OUT),patch.object(panel,"benchmark",benchmark),patch.object(panel,"version",version):panel.screen(jobs)
    arm=data.read(OUT/"selection.json")["selected"]
    if arm:
        e=panel.league_eval
        league.write_locked(OUT/"against-selector.json",e.compare(e.label(parent.BASE),e.label(arm),"screen",list(data.SEEDS)))


def report():
    assert all(int((RUN/(k+".status")).read_text())==0 for k in ("lock","fit","controls","games","select","screen"))
    sel=data.read(OUT/"selection.json");v=data.read(OUT/"verified.json")
    md=["# Conservative offline improvement of two PPO proposal slots","",
        "The average and lower-percentile rules used the same 48 bootstrapped public action-value fits per original seed. All four policies then played 128 full games with identical native previews. The PPO control was frozen before this panel.","",
        "| Policy | Weighted win rate | Change vs 67.92% player, points [paired 95%] | Changed sets / offers | Additional outsiders played |","|---|---:|---:|---:|---:|"]
    for i,(arm,title) in enumerate(zip(ARMS,("Reference selector","Coverage-return PPO","Mean estimated advantage","Tenth-percentile estimated advantage"),strict=True)):
        d=sel["paired"].get(arm+"/"+parent.BASE);diff="—" if not d else f"{100*d['delta']:+.2f} [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}]"
        logs=[r["audit"][i] for r in sel["fixtures"]]
        counts=f"{sum(g.get('proposal_set_changed',0) for g in logs)} / {sum(g.get('proposal_offers',0) for g in logs)}"
        md.append(f"| {title} | {sel['scores'][arm]:.2%} | {diff} | {counts} | {sum(g.get('new_outsiders_played',0) for g in logs)} |")
    d=sel["paired"][study.LOW+"/"+study.MEAN];lo,hi=d["interval"]
    md+=["",f"Pessimism changed score by {100*d['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}] relative to the same ensemble's mean. It improved {d['improved']} fixtures and worsened {d['worsened']}.",
          "",f"Selected for the league: {sel['selected'] or 'neither fitted value rule'}.",
          f"640-game score: {v['screen']['weighted_score']:.2%}." if v["screen"] else "",
          f"Independent 1,280-game score: {v['confirmation']['weighted_score']:.2%}." if v["confirmation"] else "",
          "","[Protocol](protocol.md) · [Native branch outcomes and training rosters](../sketch5-mb-champion-proposal-coverage/boards.json) · [Exact matchups and scores](selection.json) · [Team matrix](team-matrix.md) · [League verification](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    table=["# Teams for the conservative proposal comparison","","All four players used the native preview. The first two slots of each four were the leads.","",
           "| Seed | Opponent | Our six | Their six | Our four | Their four | Seat | Simulator seed |","|---|---|---|---|---|---|---|---|"]
    for r in sel["fixtures"]:table.append(f"| {r['seed']} | {r['op']} | {Path(r['own']).stem} | {Path(r['foe']).stem} | {r['lineup']} | {r['opp_lineup']} | {r['seat']} | {r['sim']} |")
    table+=["","| Six | 1 | 2 | 3 | 4 | 5 | 6 |","|---|---|---|---|---|---|---|"]
    for t in sorted({r[k] for r in sel["fixtures"] for k in ("own","foe")}):table.append("| "+" | ".join([Path(t).stem,*names(t)])+" |")
    (OUT/"team-matrix.md").write_text("\n".join(table)+"\n");print("\n".join(md),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("controls","games","select","screen","report"));p.add_argument("--jobs",type=int,default=32)
    a=p.parse_args();data.init()
    if a.stage in ("controls","games"):games(a.stage=="controls",a.jobs)
    elif a.stage=="select":select()
    elif a.stage=="screen":screen(a.jobs)
    else:report()

