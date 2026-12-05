"""Keep eight search slots and vary the allocation to joint PPO candidates."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import eval_mb_coupled_shortlist_choice as heads
import eval_mb_champion_proposal_coverage as coverage

source,fit=coverage.study,coverage.fit
data,s,league=source.data,source.s,source.league
NAME="sketch5-mb-joint-proposal-width"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
BASE,FOUR,SIX,LEARN= heads.study.BASE,"fourjointoutsiders","sixjointoutsiders","fourlearnedjointoutsiders"
ARMS=(BASE,FOUR,SIX,LEARN)
ordinary=s.old.ordinary


def lock():
    pool=data.read(s.OUT/"inputs.json")["validation_teams"]
    prev=data.read(heads.OUT/"inputs.json")["matrix"]
    groups=[prev,data.fixture_bank(),s.old.base.matrix(),s.old.matrix(),s.prior.fresh_matrix(),
            data.read(source.parent.OUT/"native-order-lock.json")["matrix"]]
    for out in (source.OUT,heads.study.prior.OUT,heads.study.prior.fallen.OUT,heads.study.prior.conservative.OUT,
                source.incumbent.study.OUT,s.OUT,source.recent.OUT):
        doc=data.read(out/"inputs.json");groups.extend(doc[k] for k in ("matrix","cases") if k in doc)
    used={tuple(sorted((r["own"],r["foe"]))) for group in groups for r in group}
    rng=np.random.default_rng(87142639);matrix=[]
    for i in range(64):
        for _ in range(100000):
            a,b=rng.choice(pool,2,replace=False).tolist();pair=tuple(sorted((a,b)))
            if pair not in used:break
        else:raise ValueError("could not find fresh fixtures")
        used.add(pair)
        for d,(own,foe) in enumerate(((a,b),(b,a))):
            matrix.append(dict(prev[2*i+d],own=own,foe=foe,sim=1891870000+37*i+d))
    refs=[Path(__file__),OUT/"protocol.md",heads.OUT/"inputs.json",source.OUT/"pool-audit.json",
          heads.study.prior.fallen.RUN/(BASE+".cjs"),Path(source.__file__),*[fit.path(source.COVER,k) for k in data.SEEDS]]
    league.write_locked(OUT/"inputs.json",dict(matrix=matrix,hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs}))


def policy(seed,arm,own,foe,audit):
    player=heads.study.prior.fallen.study.policy(seed,BASE,own,foe,audit)
    if arm==BASE:return player
    @torch.no_grad()
    def play(match,view,raw):
        packet={}
        def protect(pairs,lp,phi,scores):
            initial=ordinary(pairs,lp,phi,scores)
            if len(initial)!=8 or len(pairs)<14:return initial
            old=source.ORIGINAL(seed,raw,view,initial,pairs)
            built=source.pool(seed,raw,view,initial,pairs,old)
            if built is None:return initial
            ids,z=built
            if arm==FOUR:chosen=ids[:4]
            elif arm==SIX:chosen=ids
            else:
                obs={k:t[0].numpy() for k,t in raw.items()}
                frame=s.actor.frame(seed,obs,view,only=pairs[ids].tolist())
                ref=s.actor.frozen(seed,s.original.fit.TARGET,s.actor.UPDATES)([frame])[0][0].numpy()
                logits=fit.frozen(source.COVER,seed)([fit.example(frame,z,ref)])[0].numpy()
                order=np.argsort(-logits,kind="stable")
                first=fit.SUBSETS[int(order[0])]
                second=next(fit.SUBSETS[int(i)] for i in order if set(first).isdisjoint(fit.SUBSETS[int(i)]))
                chosen=[ids[j] for j in (*first,*second)]
            full=[*initial[:8-len(chosen)],*chosen]
            assert len(full)==len(set(full))==8
            packet.update(full=full,added={tuple(pairs[j].tolist()) for j in set(full)-set(initial[:6]+old[:2])})
            # The existing planner joins the first six protected entries and two returned entries.
            return full[:6]+initial[6:]
        def remaining(k,ob,v,first,pairs):
            if "full" not in packet:return source.ORIGINAL(k,ob,v,first,pairs)
            assert first[:6]==packet["full"][:6]
            return packet["full"][6:]
        with patch.object(s.old,"ordinary",protect),patch.object(s.old,"proposals",remaining):
            action=player(match,view,raw)
        if packet:
            audit["wide_requests"]=audit.get("wide_requests",0)+1
            audit["new_moves_executed"]=audit.get("new_moves_executed",0)+int(tuple(np.asarray(action).tolist()) in packet["added"])
        return action
    return play


def path(r,a):return RUN/"games"/a/f"{r['index']}-{r['direction']}.json"


def game(task):
    with patch.object(s.old.exp.games,"RUN",RUN),patch.object(s.old.exp.games,"policy",policy):s.old.exp.games.game(task)


def games(jobs):
    rows=data.read(OUT/"inputs.json")["matrix"]
    todo=[(r,a) for r in rows for a in ARMS if not path(r,a).exists()]
    rng=np.random.default_rng(735218);s.old.exp.pool(game,[todo[j] for j in rng.permutation(len(todo))],jobs)


def select():
    with patch.object(coverage,"ARMS",ARMS),patch.object(coverage,"OUT",OUT),patch.object(coverage,"path",path):coverage.select()


def version(arm,seed):
    refs=[OUT/"inputs.json",OUT/"selection.json",heads.study.prior.fallen.RUN/(BASE+".cjs")]
    if arm==LEARN:refs.append(fit.path(source.COVER,seed))
    dest=OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(dest,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs});return dest


def benchmark(job):
    with patch.object(heads,"policy",policy):heads.benchmark(job)


def screen(jobs):
    e=heads.compare.panel
    with patch.object(e,"OUT",OUT),patch.object(e,"benchmark",benchmark),patch.object(e,"version",version):e.screen(jobs)
    arm=data.read(OUT/"selection.json")["selected"]
    if arm:
        h=e.league_eval;league.write_locked(OUT/"against-corrected.json",h.compare(h.label(BASE),h.label(arm),"screen",list(data.SEEDS)))


def report():
    assert all(int((RUN/f"{k}.status").read_text())==0 for k in ("lock","games","select","screen"))
    r=data.read(OUT/"selection.json");v=data.read(OUT/"verified.json")
    titles=("Two PPO slots, original","Four PPO slots, fixed ranking","Six PPO slots, fixed ranking","Four PPO slots, learned ranking")
    lines=["# Giving joint PPO more of the search budget","",
           "The same corrected simulator, preview, frozen final selector and eight-candidate search played 128 complete games per arm. Each outside candidate is a full doubles command with both allied moves or switches.","",
           "| Allocation | Weighted full-game score | Change vs original, points [paired 95%] | New moves executed / wider requests |","|---|---:|---:|---:|"]
    def difference(d):
        lo,hi=d["interval"];return f"{100*d['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
    for i,(a,title) in enumerate(zip(ARMS,titles,strict=True)):
        d=r["paired"].get(a+"/"+BASE)
        stats=[g["audits"][i] for g in r["fixtures"]]
        count=f"{sum(t.get('new_moves_executed',0) for t in stats)} / {sum(t.get('wide_requests',0) for t in stats)}" if i else "Reference"
        lines.append(f"| {title} | {r['scores'][a]:.2%} | {difference(d) if d else 'Reference'} | {count} |")
    lines+=["",f"At identical four-slot width the learned ranking changed score by {difference(r['paired'][LEARN+'/'+FOUR])} points versus the fixed ranking.",
            "",f"Promoted to the frozen league: {r['selected'] or 'none'}."]
    if v["screen"]:lines.append(f"Frozen score over 640 complete games: {v['screen']['weighted_score']:.2%}.")
    if v["confirmation"]:lines.append(f"Independent score over 1,280 complete games: {v['confirmation']['weighted_score']:.2%}.")
    lines+=["","[Exact teams and native fours](team-matrix.md) · [Locked protocol](protocol.md) · [All paired comparisons](selection.json)"]
    (OUT/"README.md").write_text("\n".join(lines)+"\n")
    with patch.object(heads.matrix_report.exp,"OUT",OUT):heads.matrix_report.main()
    print("\n".join(lines),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("lock","games","select","screen","report"));p.add_argument("--jobs",type=int,default=40)
    a=p.parse_args();data.init();RUN.mkdir(parents=True,exist_ok=True)
    if a.stage=="lock":lock()
    elif a.stage=="games":games(a.jobs)
    elif a.stage=="select":select()
    elif a.stage=="screen":screen(a.jobs)
    else:report()

