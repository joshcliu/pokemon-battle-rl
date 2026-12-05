"""Play the eight-candidate shortlist challengers from native team preview."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import train_mb_champion_proposal_coverage as fit
from report_mb_belief_team_matrix import names

study=fit.study
s,data,league,OUT,RUN,ARMS=study.s,study.data,study.league,study.OUT,study.RUN,study.ARMS


def policy(seed,arm,own,foe,audit):
    ref=study.incumbent.policy(seed,study.BASE,own,foe,audit)
    @torch.no_grad()
    def act(m,view,raw):
        offered={}
        def choose(k,ob,v,ordinary,pairs):
            old=study.ORIGINAL(k,ob,v,ordinary,pairs)
            if len(old)<2 or len(pairs)<len(ordinary)+6:return old
            new=old[:2]
            if arm!=study.BASE:
                pool,z=study.pool(k,ob,v,ordinary,pairs,old)
                if arm==study.DIVERSE:which=(0,2)
                else:
                    frame=s.actor.frame(k,{x:t[0].numpy() for x,t in ob.items()},v,only=pairs[pool].tolist())
                    orig=s.actor.frozen(k,s.original.fit.TARGET,s.actor.UPDATES)([frame])[0][0].numpy()
                    example=fit.example(frame,z,orig)
                    which=fit.SUBSETS[int(fit.frozen(arm,k)([example]).argmax())]
                new=[pool[j] for j in which]
            assert len(set(new))==2 and set(new).isdisjoint(ordinary)
            offered.update(current={tuple(row) for row in pairs[new].tolist()},original={tuple(row) for row in pairs[old[:2]].tolist()})
            return new
        with patch.object(s.old,"proposals",choose):result=ref(m,view,raw)
        if offered:
            played=tuple(np.asarray(result).tolist())
            audit["proposal_offers"]=audit.get("proposal_offers",0)+1
            audit["proposal_set_changed"]=audit.get("proposal_set_changed",0)+int(offered["current"]!=offered["original"])
            audit["outsiders_played"]=audit.get("outsiders_played",0)+int(played in offered["current"])
            audit["new_outsiders_played"]=audit.get("new_outsiders_played",0)+int(played in offered["current"]-offered["original"])
        return result
    return act


def path(r,arm):return RUN/"games"/arm/f"{r['index']}-{r['direction']}.json"


def game(task):
    runner=s.old.exp.games
    with patch.object(runner,"RUN",RUN),patch.object(runner,"policy",policy):runner.game(task)


def games(control,jobs):
    arms=ARMS[:2] if control else ARMS[2:]
    files=[Path(__file__),OUT/"inputs.json",Path(fit.__file__)]
    if not control:files.extend(fit.path(a,k) for a in arms for k in data.SEEDS)
    league.write_locked(OUT/("control-lock.json" if control else "game-lock.json"),{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files})
    tasks=[(r,arm) for r in data.read(OUT/"inputs.json")["matrix"] for arm in arms if not path(r,arm).exists()]
    order=np.random.default_rng(459633).permutation(len(tasks));s.old.exp.pool(game,[tasks[j] for j in order],jobs)


def select():
    rows=[]
    for r in data.read(OUT/"inputs.json")["matrix"]:
        g=[data.read(path(r,a)) for a in ARMS]
        assert all(v[k]==g[0][k] for v in g for k in (*r,"lineup","opp_lineup"))
        rows.append(dict(**r,lineup=g[0]["lineup"],opp_lineup=g[0]["opp_lineup"],
                         scores=[v["score"] for v in g],digests=[v["digest"] for v in g],audits=[v["audit"] for v in g]))
    pt=np.zeros(4);boot=np.zeros((24000,4));per={}
    rng=np.random.default_rng(914721)
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        group=[r for r in rows if r["op"]==op];means=[]
        for i in sorted({r["index"] for r in group}):
            a,b=sorted((r for r in group if r["index"]==i),key=lambda r:r["direction"])
            assert (a["own"],a["foe"],a["seed"])==(b["foe"],b["own"],b["seed"])
            means.append(np.mean([a["scores"],b["scores"]],axis=0))
        x=np.array(means)
        per[op]=x.mean(0).tolist();pt+=w*x.mean(0);boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    dif={}
    for i in range(1,4):
        for j in range(i):
            dif[ARMS[i]+"/"+ARMS[j]]=dict(delta=float(pt[i]-pt[j]),interval=np.quantile(boot[:,i]-boot[:,j],[.025,.975]).tolist(),
                   improved=sum(r["scores"][i]>r["scores"][j] for r in rows),worsened=sum(r["scores"][i]<r["scores"][j] for r in rows))
    k=1+int(pt[1:].argmax())
    winner=ARMS[k] if pt[k]>=pt[0]+.01-1e-12 else None
    league.write_locked(OUT/"selection.json",dict(selected=winner,scores=dict(zip(ARMS,pt.tolist(),strict=True)),paired=dif,by_opponent=per,fixtures=rows))
    print(pt,winner,flush=True)


def version(arm,seed):
    files=[OUT/"inputs.json",OUT/"selection.json",OUT/("control-lock.json" if arm==study.DIVERSE else "game-lock.json")]
    if arm in ARMS[2:]:files.append(fit.path(arm,seed))
    dest=OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(dest,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files})
    return dest


def benchmark(job):
    arm,t=job
    if arm=="parent":return s.old.base.labels.inc.ev.play(job)
    assert arm in ARMS[1:]
    def factory(mode,seed,own,foe,role,checkpoint=None):
        if role=="candidate":return policy(seed,arm,own,foe,{})
        return data.context.ORIGINAL(mode,seed,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):league.play(t)


def screen(jobs):
    panel=study.incumbent.prior.panel
    with patch.object(panel,"OUT",OUT),patch.object(panel,"benchmark",benchmark),patch.object(panel,"version",version):panel.screen(jobs)
    arm=data.read(OUT/"selection.json")["selected"]
    if arm:
        e=panel.league_eval
        league.write_locked(OUT/"against-selector.json",e.compare(e.label(study.BASE),e.label(arm),"screen",list(data.SEEDS)))


def report():
    assert all(int((RUN/(k+".status")).read_text())==0 for k in ("lock","roots","end","controls","fit","validation","games","select","screen"))
    scores=data.read(OUT/"selection.json");v=data.read(OUT/"verified.json");b=data.read(OUT/"branch-eval.json")
    num=data.read(OUT/"returns.json")["games"];boards=data.read(OUT/"boards.json")
    md=["# Can PPO supply a better pair of alternatives against search champions?","",
        f"Each seed-specific policy trained from the same pooled {sum(bool(r['board']) and not r['validation'] for r in boards)} champion positions. The {len(b['rows'])} held positions came from separate rosters. We played {num:,} native terminal continuations. Each of the four policies then played 128 new full games from the native four-Pokémon preview against all five league opponents.","",
        "| Two outsider slots | Held independent-draw gain vs original executed move, points [95%] | Full-game score | Difference vs incumbent, points [95%] | Sets changed / offers | New moves played |",
        "|---|---:|---:|---:|---:|---:|"]
    titles=("Original PPO slots, 67.92% incumbent","One deterministic tactical alternative","Mean-return shortlist PPO","Coverage-return shortlist PPO")
    for i,(a,title) in enumerate(zip(ARMS,titles,strict=True)):
        lo,hi=b["ci"][i];d=scores["paired"].get(a+"/"+study.BASE)
        delta="—" if not d else f"{100*d['delta']:+.2f} [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}]"
        audits=[r["audits"][i] for r in scores["fixtures"]]
        count=f"{sum(x.get('proposal_set_changed',0) for x in audits)} / {sum(x.get('proposal_offers',0) for x in audits)}"
        md.append(f"| {title} | {100*b['coverage'][i]:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] | {scores['scores'][a]:.2%} | {delta} | {count} | {sum(x.get('new_outsiders_played',0) for x in audits)} |")
    d=scores["paired"][study.COVER+"/"+study.MEAN];lo,hi=d["interval"]
    md+=["",f"Coverage credit versus average terminal credit changed full-game score by {100*d['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]. The independent-draw comparison lets a small set of separate continuations pick a move. The live selector still uses the original search and PPO policy.",
        "",f"Selected for frozen evaluation: {scores['selected'] or 'no challenger'}.",
        f"Frozen league score: {v['screen']['weighted_score']:.2%}." if v["screen"] else "",
        f"Independent 1,280-game score: {v['confirmation']['weighted_score']:.2%}." if v["confirmation"] else "",
        "","[Protocol](protocol.md) · [Every training roster, lineup and move](boards.json) · [Branch comparisons](branch-eval.json) · [Full games with native fours](selection.json) · [Exact team matrix](team-matrix.md) · [League verification](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    matrix=["# Exact full-game teams and opening fours","","Every candidate played every row. The first two slots in each four were the leads.","",
        "| Model seed | Opponent | Our six | Their six | Our four | Their four | Seat | Battle seed |","|---|---|---|---|---|---|---|---|"]
    for r in scores["fixtures"]:matrix.append(f"| {r['seed']} | {r['op']} | {Path(r['own']).stem} | {Path(r['foe']).stem} | {r['lineup']} | {r['opp_lineup']} | {r['seat']} | {r['sim']} |")
    matrix+=["","| Team | 1 | 2 | 3 | 4 | 5 | 6 |","|---|---|---|---|---|---|---|"]
    for t in sorted({r[k] for r in scores["fixtures"] for k in ("own","foe")}):
        matrix.append("| "+" | ".join([Path(t).stem,*names(t)])+" |")
    (OUT/"team-matrix.md").write_text("\n".join(matrix)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("controls","games","select","screen","report"));p.add_argument("--jobs",type=int,default=44)
    a=p.parse_args();data.init()
    if a.stage in ("controls","games"):games(a.stage=="controls",a.jobs)
    elif a.stage=="select":select()
    elif a.stage=="screen":screen(a.jobs)
    else:report()

