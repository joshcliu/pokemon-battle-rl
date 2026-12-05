"""Score on-policy PPO and counterfactual PPO on the same complete doubles games."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import mb_onpolicy_search_credit as study
from report_mb_belief_team_matrix import names

s,data,league,OUT,RUN,ARMS=study.s,study.data,study.league,study.OUT,study.RUN,study.ARMS
PARITY="initialonpolicyofferparity"


def policy(seed,arm,own,foe,audit):
    if arm in ARMS[:2]:return study.prior.policy(seed,arm,own,foe,audit)
    if arm==PARITY:player=study.Player(seed,study.PG,0,own,foe,audit)
    else:player=study.Player(seed,arm,2,own,foe,audit)
    return lambda m,v,obs:player.act(m,v,obs)[0]


def path(r,a):return RUN/"games"/a/f"{r['index']}-{r['direction']}.json"


def game(job):
    with patch.object(s.old.exp.games,"RUN",RUN),patch.object(s.old.exp.games,"policy",policy):s.old.exp.games.game(job)


def games(controls,jobs):
    rows=data.read(OUT/"inputs.json")["matrix"]
    arms=ARMS[:2] if controls else ARMS[2:]
    refs=[Path(__file__),OUT/"inputs.json",Path(study.__file__)]
    if not controls:refs.extend(study.parameter_path(a,k,2) for a in arms for k in data.SEEDS)
    league.write_locked(OUT/("control-lock.json" if controls else "game-lock.json"),{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    tasks=[(r,a) for r in rows for a in arms if not path(r,a).exists()]
    rng=np.random.default_rng(8210346);s.old.exp.pool(game,[tasks[j] for j in rng.permutation(len(tasks))],jobs)
    if controls:
        chosen=[next(r for r in rows if r["seed"]==k and r["op"]==op) for k in data.SEEDS for op in league.OPPONENTS]
        s.old.exp.pool(game,[(r,PARITY) for r in chosen if not path(r,PARITY).exists()],min(jobs,20))
        for r in chosen:
            a,b=data.read(path(r,PARITY)),data.read(path(r,study.BASE))
            assert all(a[k]==b[k] for k in ("score","lineup","opp_lineup","digest"))
        league.write_locked(OUT/"parity.json",dict(complete_transcripts=len(chosen),fixtures=chosen))


def select():
    rows=[]
    for r in data.read(OUT/"inputs.json")["matrix"]:
        g=[data.read(path(r,a)) for a in ARMS]
        assert all(x[k]==g[0][k] for x in g for k in (*r,"lineup","opp_lineup"))
        rows.append(dict(**r,lineup=g[0]["lineup"],opp_lineup=g[0]["opp_lineup"],scores=[v["score"] for v in g],
                         digests=[v["digest"] for v in g],audits=[v["audit"] for v in g]))
    weights=data.read(league.OUT/"weights.json")["weights"]
    rng=np.random.default_rng(5129812)
    by={};point=np.zeros((2,4));boot=np.zeros((2,16000,4))
    for panel in (0,1):
        assert sum(r["panel"]==panel for r in rows)==128
        for op,w in weights.items():
            group=[r for r in rows if r["op"]==op and r["panel"]==panel];v=[]
            for key in sorted({r["index"] for r in group}):
                a,b=sorted((r for r in group if r["index"]==key),key=lambda t:t["direction"])
                assert (a["own"],a["foe"],a["seed"])==(b["foe"],b["own"],b["seed"])
                v.append(np.mean([a["scores"],b["scores"]],axis=0))
            x=np.asarray(v);point[panel]+=w*x.mean(0)
            by.setdefault(op,[]).append(x.mean(0).tolist())
            boot[panel]+=w*x[rng.integers(len(x),size=(boot.shape[1],len(x)))].mean(1)
    rates=point.mean(0);pooled=boot.mean(0);paired={}
    for i in range(1,4):
        for j in range(i):
            paired[ARMS[i]+"/"+ARMS[j]]=dict(delta=rates[i]-rates[j],interval=np.quantile(pooled[:,i]-pooled[:,j],[.025,.975]).tolist(),
                 improved=sum(r["scores"][i]>r["scores"][j] for r in rows),worsened=sum(r["scores"][i]<r["scores"][j] for r in rows))
    k=2+int(rates[2:].argmax())
    winner=ARMS[k] if rates[k]>=rates[:2].max()+.01-1e-12 and np.all(point[:,k]>=point[:,0]-1e-12) else None
    league.write_locked(OUT/"selection.json",dict(scores=dict(zip(ARMS,rates.tolist(),strict=True)),panels=point.tolist(),
          paired=paired,by_opponent=by,selected=winner,fixtures=rows));print(rates,point,winner,flush=True)


def version(arm,seed):
    files=[OUT/"game-lock.json",OUT/"selection.json",study.parameter_path(arm,seed,2)]
    dest=OUT/"versions"/f"{arm}-{seed}.json";league.write_locked(dest,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files});return dest


def benchmark(job):
    arm,t=job
    if arm=="parent":return s.old.base.labels.inc.ev.play(job)
    def factory(mode,k,own,foe,role,checkpoint=None):
        if role=="candidate":return policy(k,arm,own,foe,{})
        return data.context.ORIGINAL(mode,k,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):league.play(t)


def screen(jobs):
    panel=study.prior.heads.compare.panel
    with patch.object(panel,"OUT",OUT),patch.object(panel,"benchmark",benchmark),patch.object(panel,"version",version):panel.screen(jobs)
    winner=data.read(OUT/"selection.json")["selected"]
    if winner:
        e=panel.league_eval
        d={"screen":e.compare(e.label(study.BASE),e.label(winner),"screen",list(data.SEEDS))}
        if data.read(OUT/"verified.json")["confirmation"]:
            with patch.dict(league.PANELS,{"confirmation":(5,9)}):
                d["confirmation"]=e.compare(e.label(study.BASE),e.label(winner),"confirmation",list(data.SEEDS))
        league.write_locked(OUT/"against-guided.json",d)


def report():
    keys=("lock","rollouts0","branches0","fit1pg","fit1b","rollouts1pg","rollouts1b","branches1","fit2pg","fit2b","controls","games","select","screen")
    assert all((RUN/(k+".status")).read_text().strip()=="0" for k in keys)
    sel=data.read(OUT/"selection.json");v=data.read(OUT/"verified.json")
    extra=sum(r["games"] for u in (0,1) for r in data.read(OUT/f"counterfactuals-{u}.json"))
    initial=data.read(OUT/"trajectories-sharedinitial-0.json")
    assert len(initial)==512 and all(sum(r["seed"]==k for r in initial)==128 for k in data.SEEDS)
    labels=("Previously confirmed joint proposer","Separate proposer, frozen","On-policy PPO","On-policy PPO plus paired native returns")
    def diff(d):return f"{100*d['delta']:+.2f} [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}]"
    lines=["# Training the proposer on the games it actually reaches","",
        f"Each learner collected 1,024 complete training games across four original model seeds and two updates. They shared the first 512, then each played the second 512 using its updated policy. The counterfactual arm also played {extra:,} native continuations. Search picked the physical move throughout. Zero-update greedy decoding reproduced the incumbent's complete transcript on {data.read(OUT/'parity.json')['complete_transcripts']} fixtures.","",
        "| Player | First 128 | Second 128 | Pooled score | Change vs joint proposer, points [paired 95%] |","|---|---:|---:|---:|---:|"]
    for j,(a,label) in enumerate(zip(ARMS,labels,strict=True)):
        d=sel["paired"].get(a+"/"+study.BASE)
        lines.append(f"| {label} | {sel['panels'][0][j]:.2%} | {sel['panels'][1][j]:.2%} | {sel['scores'][a]:.2%} | {diff(d) if d else 'Reference'} |")
    lines+=["",f"The incremental effect of adding matched terminal feedback was {diff(sel['paired'][study.BRANCH+'/'+study.PG])} points. The locked promotion decision was {sel['selected'] or 'no learner advanced'}.","",
            "| Training actor | Update | Eligible visits | Visits with different executed moves | Changed greedy shortlist on those visits | Mean empirical KL |","|---|---:|---:|---:|---:|---:|"]
    for a in ARMS[2:]:
        for u in (1,2):
            ms=[data.read(study.parameter_path(a,k,u)) for k in data.SEEDS]
            lines.append(f"| {labels[ARMS.index(a)]} | {u} | {sum(x['offers'] for x in ms)} | {sum(x['variable_visits'] for x in ms)} | {sum(x['changed'] for x in ms)} | {np.mean([x['kl'] for x in ms]):.4f} |")
    for k in ("screen","confirmation"):
        if v[k]:
            d=data.read(OUT/"against-guided.json")[k]
            lines+=["",f"{k.capitalize()} used {v[k]['games']:,} games and scored {v[k]['weighted_score']:.2%}. The paired change versus the preceding guided proposer was {100*d['weighted_delta']:+.2f} points [{100*d['paired_95_ci'][0]:+.2f}, {100*d['paired_95_ci'][1]:+.2f}]."]
    lines+=["","[Exact training and evaluation teams](teams.md) · [Protocol](protocol.md) · [Every paired full-game result](selection.json) · [Verified league scores](verified.json)"]
    (OUT/"README.md").write_text("\n".join(lines)+"\n");print("\n".join(lines),flush=True)
    md=["# Actual tournament teams and native lineups","",
        "The first two slots in each four are the leads. Each validation row was identical for all four tested policies. The two selection panels used different roster pairs.","",
        "| Panel | Seed | Opponent | Our team | Their team | Our four | Their four | Seat | Simulator seed |","|---|---:|---|---|---|---|---|---|---:|"]
    def row(r,p):return f"| {p} | {r['seed']} | {r['op']} | {Path(r['own']).stem} | {Path(r['foe']).stem} | {r['lineup']} | {r['opp_lineup']} | {r['seat']} | {r['sim']} |"
    md.extend(row(r,r["panel"]+1) for r in sel["fixtures"])
    md+=["","## On-policy fitting games","","| Update and learner | Seed | Opponent | Our team | Their team | Our four | Their four | Seat | Simulator seed |","|---|---:|---|---|---|---|---|---|---:|"]
    train=list(initial)
    md.extend(row(r,"1, both") for r in initial)
    for a in ARMS[2:]:
        eps=data.read(OUT/f"trajectories-{a}-1.json");train.extend(eps);md.extend(row(r,f"2, {a}") for r in eps)
    md+=["","## Roster key","","| Team | 1 | 2 | 3 | 4 | 5 | 6 |","|---|---|---|---|---|---|---|"]
    for p in sorted({r[k] for r in train+sel["fixtures"] for k in ("own","foe")}):md.append("| "+" | ".join([Path(p).stem,*names(p)])+" |")
    (OUT/"teams.md").write_text("\n".join(md)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("controls","games","select","screen","report"));p.add_argument("--jobs",type=int,default=40)
    a=p.parse_args();data.init();RUN.mkdir(parents=True,exist_ok=True)
    if a.stage in ("controls","games"):games(a.stage=="controls",a.jobs)
    elif a.stage=="select":select()
    elif a.stage=="screen":screen(a.jobs)
    else:report()

