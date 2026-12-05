"""Compare training and decoding symmetry in a matched full-game factorial."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_augmented_joint_actor as study
from report_mb_belief_team_matrix import names

s,data,league,OUT,RUN,ARMS=study.s,study.data,study.league,study.OUT,study.RUN,study.ARMS
parent=study.study.parent


def policy(seed,arm,own,foe,audit):
    if arm in ARMS[:2]:return study.coord.previous.policy(seed,arm,own,foe,audit)
    source=parent.frozen(seed,study.study.PPO,3)
    gate=study.frozen(seed) if arm in (study.AUGMENT,study.BOTH) else study.fit.frozen(seed,study.NATIVE)
    context={}
    def score(examples,shared):
        lp,v=source(examples,shared)
        assert len(examples)==1
        k=int(lp[0].argmax())
        audit["final_choices"]=audit.get("final_choices",0)+1
        if k:
            audit["gate_offers"]=audit.get("gate_offers",0)+1
            x=study.fit.pack(examples[0],k)
            views=[x]
            if arm in (study.AVERAGE,study.BOTH):
                other=[study.other_view(x,context["view"],context["raw"],seed,a,f) for a,f in study.coord.mirror.TRANSFORMS[1:]]
                valid=[v for v in other if v is not None]
                study.recenter(valid,seed)
                views.extend(x if r is None else r for r in other)
                audit["unsupported"]=audit.get("unsupported",0)+len(other)-len(valid)
            prob=gate(views).sigmoid()
            accepted=bool(prob.mean()>.5)
            audit["gate_accepted"]=audit.get("gate_accepted",0)+int(accepted)
            audit["changed_by_averaging"]=audit.get("changed_by_averaging",0)+int(accepted!=bool(prob[0]>.5))
            if not accepted:k=0
        chosen=torch.full_like(lp,-1);chosen[0,k]=0
        return chosen,v
    with patch.object(parent,"frozen",lambda *args:score):
        base=parent.policy(seed,study.study.PPO,3,own,foe,audit)
    def step(m,v,raw):
        context.update(view=v,raw=raw)
        return base(m,v,raw)
    return step


def path(r,arm):
    return RUN/"games"/arm/f"{r['index']}-{r['direction']}.json"


def game(task):
    runner=s.old.exp.games
    with patch.object(runner,"RUN",RUN),patch.object(runner,"policy",policy):runner.game(task)


def games(control,jobs):
    rows=data.read(OUT/"inputs.json")["matrix"]
    arms=ARMS[:2] if control else ARMS[2:]
    files=[Path(__file__),OUT/"inputs.json",*[study.fit.path(seed,study.NATIVE) for seed in data.SEEDS]]
    if not control:files.extend(study.path(k) for k in data.SEEDS)
    league.write_locked(OUT/("control-lock.json" if control else "game-lock.json"),{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files})
    tasks=[(r,arm) for r in rows for arm in arms if not path(r,arm).exists()]
    ix=np.random.default_rng(254622).permutation(len(tasks))
    s.old.exp.pool(game,[tasks[j] for j in ix],jobs)


def select():
    rows=[]
    for r in data.read(OUT/"inputs.json")["matrix"]:
        packets=[data.read(path(r,a)) for a in ARMS]
        assert all(v[k]==packets[0][k] for v in packets for k in (*r,"lineup","opp_lineup"))
        rows.append(dict(**r,lineup=packets[0]["lineup"],opp_lineup=packets[0]["opp_lineup"],
            scores=[p["score"] for p in packets],audit=[p["audit"] for p in packets],digests=[p["digest"] for p in packets]))
    pt=np.zeros(5);boot=np.zeros((24000,5))
    rng=np.random.default_rng(164243)
    per={}
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        group=[r for r in rows if r["op"]==op]
        points=[]
        for i in sorted({r["index"] for r in group}):
            a,b=sorted((r for r in group if r["index"]==i),key=lambda r:r["direction"])
            assert (a["own"],a["foe"],a["seed"])==(b["foe"],b["own"],b["seed"])
            points.append(np.mean([a["scores"],b["scores"]],axis=0))
        points=np.array(points)
        per[op]=points.mean(0).tolist()
        pt+=w*points.mean(0)
        boot+=w*points[rng.integers(len(points),size=(len(boot),len(points)))].mean(1)
    def contrast(coeff):
        c=np.array(coeff)
        return dict(delta=float(pt@c),interval=np.quantile(boot@c,[.025,.975]).tolist())
    contrasts={}
    for i,a in enumerate(ARMS):
        for j,b in enumerate(ARMS[:i]):
            contrasts[a+"/"+b]=contrast(np.eye(5)[i]-np.eye(5)[j])
    interaction=contrast([0,1,-1,-1,1])
    best=np.argmax(pt[2:])+2
    winner=ARMS[best] if pt[best]>=max(pt[:2])+.01-1e-12 else None
    league.write_locked(OUT/"selection.json",dict(selected=winner,scores=dict(zip(ARMS,pt.tolist(),strict=True)),
                        by_opponent=per,paired=contrasts,interaction=interaction,fixtures=rows))
    print(dict(zip(ARMS,pt.tolist(),strict=True)),interaction,winner,flush=True)


def version(arm,seed):
    refs=[OUT/"game-lock.json",OUT/"selection.json",study.fit.path(seed,study.NATIVE) if arm==study.AVERAGE else study.path(seed)]
    dest=OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(dest,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    return dest


def benchmark(job):
    arm,t=job
    if arm=="parent":return s.old.base.labels.inc.ev.play(job)
    assert arm in ARMS[2:]
    def factory(mode,seed,own,foe,role,checkpoint=None):
        if role=="candidate":return policy(seed,arm,own,foe,{})
        return data.context.ORIGINAL(mode,seed,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):league.play(t)


def screen(jobs):
    panel=study.coord.previous.prior.panel
    with patch.object(panel,"OUT",OUT),patch.object(panel,"version",version),patch.object(panel,"benchmark",benchmark):
        panel.screen(jobs)
    chosen=data.read(OUT/"selection.json")["selected"]
    if chosen:
        e=panel.league_eval
        league.write_locked(OUT/"against-slot-average.json",e.compare(e.label(study.FIXED),e.label(chosen),"screen",list(data.SEEDS)))


def report():
    stages=("lock","views","fit","controls","games","select","screen")
    assert all(int((RUN/(k+".status")).read_text())==0 for k in stages)
    sel=data.read(OUT/"selection.json")
    ver=data.read(OUT/"verified.json")
    mappings=data.read(OUT/"views.json")
    md=["# Active-slot augmentation during joint policy training","",
        f"The same {len(mappings)} physical fitting positions trained both policies. Each augmented learner saw every coordinate system twice per board in eight epochs. Of {len(mappings)*3} alternate training encodings, {sum(r['unsupported'] for r in mappings)} required the native fallback. All five players started from native preview on the same 128 new full-game fixtures.","",
        "| Training and play | Weighted full-game score | Difference vs native learner, points [paired 95%] | Joint PPO orders accepted / offered |",
        "|---|---:|---:|---:|"]
    titles=("Fixed search","Native training, native scoring","Native training, average probabilities","Augmented training, native scoring","Augmented training, average probabilities")
    for i,(arm,title) in enumerate(zip(ARMS,titles,strict=True)):
        d=sel["paired"].get(arm+"/"+study.NATIVE)
        diff="—" if d is None else f"{100*d['delta']:+.2f} [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}]"
        audits=[r["audit"][i] for r in sel["fixtures"]]
        use="—" if i==0 else f"{sum(a.get('gate_accepted',0) for a in audits)} / {sum(a.get('gate_offers',0) for a in audits)}"
        md.append(f"| {title} | {sel['scores'][arm]:.2%} | {diff} | {use} |")
    z=sel["interaction"];lo,hi=z["interval"]
    md+=["",f"The interaction between changing coordinates during training and averaging scores during play was {100*z['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]. Each reciprocal team pair was resampled together within its opponent.",
         "",f"Selected for the frozen league: {sel['selected'] or 'no alternative'}.",
         "",f"Frozen league score: {ver['screen']['weighted_score']:.2%}." if ver["screen"] else "",
         f"Independent 1,280-game score: {ver['confirmation']['weighted_score']:.2%}." if ver["confirmation"] else "",
         "[Protocol](protocol.md) · [Actor updates and board hashes](views.json) · [All scores and native fours](selection.json) · [Team matrix](team-matrix.md) · [League verification](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    matrix=["# Matchups for the training and scoring factorial","","Each arm played every fixture below. The first two names in each four were the leads.","",
            "| Seed | Opponent | Our six | Their six | Our four | Their four | Seat | Battle seed |","|---:|---|---|---|---|---|---|---:|"]
    for r in sel["fixtures"]:
        matrix.append(f"| {r['seed']} | {r['op']} | {Path(r['own']).stem} | {Path(r['foe']).stem} | {r['lineup']} | {r['opp_lineup']} | {r['seat']} | {r['sim']} |")
    matrix+=["","| Team | 1 | 2 | 3 | 4 | 5 | 6 |","|---|---|---|---|---|---|---|"]
    for t in sorted({r[k] for r in sel["fixtures"] for k in ("own","foe")}):
        matrix.append("| "+" | ".join([Path(t).stem,*names(t)])+" |")
    (OUT/"team-matrix.md").write_text("\n".join(matrix)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("controls","games","select","screen","report"))
    p.add_argument("--jobs",type=int,default=32)
    a=p.parse_args()
    data.init()
    if a.stage in ("controls","games"):games(a.stage=="controls",a.jobs)
    elif a.stage=="select":select()
    elif a.stage=="screen":screen(a.jobs)
    else:report()

