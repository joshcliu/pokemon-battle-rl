"""Test PPO shortlist expansion and the final policy prior factorial on matched full games."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import train_mb_ppo_alternative_moves as fit
from report_mb_belief_team_matrix import names

study,data,league,ei=fit.study,fit.data,fit.league,fit.study.ei
OUT,RUN,ARMS=study.OUT,study.RUN,study.ARMS
TITLES=("Incumbent","Incumbent shortlist, simulated value only","Original PPO outsiders","Original PPO outsiders, simulated value only",
        "Updated PPO outsiders","Updated PPO outsiders, simulated value only")


def custom(model,raw,view,seed,prior,beta,arm,audit,check):
    width,n,weights=ei.CONFIGS[ei.MODE];assert (width,n,len(weights))==(8,8,3)
    pairs,lp=ei.distribution(model,raw);phi=ei.mechanics(view,pairs);scores=lp.numpy()+phi@ei.fitted(seed)
    fallback=dict(action=pairs[scores.argsort()[::-1][0]].tolist(),pairs=pairs,ids=None,worlds=0)
    if len(pairs)<2 or any(view.force_switch):return fallback
    pos=ei.projection(view)
    if not ei.valid(pos):return fallback
    ordinary=study.ordinary(pairs,lp,phi,scores);ids=list(ordinary)
    if arm in ARMS[2:] and len(ordinary)==8 and len(pairs)>8:
        extra=study.proposals(seed,raw,view,ordinary,pairs);new=extra
        if arm in ARMS[4:] and len(extra)>1:
            inputs={k:v[0].numpy() for k,v in raw.items()}
            f=study.ppo.actor.frame(seed,inputs,view,only=[pairs[i].tolist() for i in extra])
            z=fit.trained(seed)([f])[0][0].numpy()
            new=[extra[int(i)] for i in np.argsort(-z,kind="stable")]
            audit["rank_set_changed"]=audit.get("rank_set_changed",0)+int(set(extra[:2])!=set(new[:2]))
        ids=[*ordinary[:6],*new[:2],*ordinary[6:]][:8]
        assert len(set(ids))==8 and ids[:6]==ordinary[:6]
    acts=pairs.numpy();orders=[ei.text_choice(view,acts[j].tolist()).removeprefix("/choose ") for j in ids]
    worlds=ei.engine().forecast(pos,orders,ei.public_beliefs(view,pos,prior,n),len(weights))
    if len(worlds)<2:return dict(fallback,worlds=len(worlds))
    value=ei.backed_up_values(worlds,beta,len(weights))@weights;gap=.025*(scores[ids]-scores[ids[0]])
    original=int((value+gap).argmax());plain=int(value.argmax())
    j=plain if arm in (study.PLAIN,study.FREE,study.TRAINFREE) else original
    result=dict(action=acts[ids[j]].tolist(),pairs=pairs,ids=ids,values=value,gap=gap,worlds=len(worlds))
    audit["searched"]=audit.get("searched",0)+1
    audit["offered"]=audit.get("offered",0)+int(ids!=ordinary)
    audit["outside_chosen"]=audit.get("outside_chosen",0)+int(ids[j] not in ordinary)
    audit["prior_flip"]=audit.get("prior_flip",0)+int(original!=plain)
    if check:
        reference=data.ORIGINAL_PLANNER(model,raw,view,seed,prior,beta)
        assert arm==study.PARENT and result["action"]==reference["action"] and ids==list(reference["ids"])
        np.testing.assert_allclose(value,reference["values"],rtol=0,atol=1e-9)
    return result


def policy(s,arm,own,foe,audit):
    ref=study.base.previous.reply.policy(s,study.PARENT,own,foe,audit)
    if arm==study.PARENT and not audit.get("check"):return ref
    @torch.no_grad()
    def act(m,view,raw):
        def choose(*args):return custom(*args,arm,audit,audit.get("check",False))
        with patch.object(league,"plan",choose):return ref(m,view,raw)
    return act


def path(r,a):return RUN/"games"/a/f"{r['index']}-{r['direction']}.json"


def game(t):
    with patch.object(study.exp.games,"RUN",RUN),patch.object(study.exp.games,"policy",policy):study.exp.games.game(t)


def parity(jobs):
    from hashlib import sha256
    import json
    rows=data.read(OUT/"inputs.json")["matrix"]
    verified=[]
    for i,op in enumerate(league.OPPONENTS):
        r=next(r for r in rows if r["op"]==op and r["seed"]==data.SEEDS[i%4]);game((r,study.PARENT))
        ref=data.read(path(r,study.PARENT));audit={"check":True}
        choose=policy(r["seed"],study.PARENT,r["own"],r["foe"],audit)
        m=data.Match();league.league_opponent(m,r["op"],r["own"],r["foe"])
        m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native");torch.manual_seed(r["sim"]+700000000)
        while True:
            done,reward=m.step(choose(m,m.view,data.batch_obs(m.obs())))
            if done:break
        digest=sha256(json.dumps(m.battle.input_log[2:],sort_keys=True,separators=(",",":")).encode()).hexdigest()
        assert digest==ref["digest"] and (1+reward)/2==ref["score"] and audit.get("searched",0)>0
        verified.append(dict(**r,digest=digest,turns=m.battle.turn,searched=audit["searched"]))
    league.write_locked(OUT/"parity.json",verified)


def games(arms,jobs):
    files=[Path(__file__),Path(study.__file__),OUT/"inputs.json",OUT/"parity.json"]
    if arms==ARMS[4:]:files+=[Path(fit.__file__),OUT/"fitting.json",OUT/"branches.json",*[fit.path(s) for s in data.SEEDS]]
    league.write_locked(OUT/("updated-lock.json" if arms==ARMS[4:] else "control-lock.json"),{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files})
    rows=data.read(OUT/"inputs.json")["matrix"]
    todo=[(r,a) for r in rows for a in arms if not path(r,a).exists()]
    k=np.random.default_rng(8092225).permutation(len(todo));study.exp.pool(game,[todo[i] for i in k],jobs)


def select():
    rows=[]
    for r in data.read(OUT/"inputs.json")["matrix"]:
        games=[data.read(path(r,a)) for a in ARMS]
        assert all(g[k]==games[0][k] for g in games for k in (*r,"lineup","opp_lineup"))
        rows.append(dict(**r,lineup=games[0]["lineup"],opp_lineup=games[0]["opp_lineup"],
                         scores=[g["score"] for g in games],digests=[g["digest"] for g in games],audit=[g["audit"] for g in games]))
    mean=np.zeros(6);boot=np.zeros((24000,6));by={};rng=np.random.default_rng(725344)
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        subset=[r for r in rows if r["op"]==op];pair=[]
        for i in sorted({r["index"] for r in subset}):
            a,b=sorted([r for r in subset if r["index"]==i],key=lambda r:r["direction"])
            assert (a["own"],a["foe"],a["seed"])==(b["foe"],b["own"],b["seed"])
            pair.append(np.mean([a["scores"],b["scores"]],axis=0))
        x=np.array(pair);by[op]=x.mean(0).tolist();mean+=w*x.mean(0)
        boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    pairs={}
    for i,j in [(k,0) for k in range(1,6)]+[(4,2),(5,3),(3,2),(5,4),(3,1),(5,1)]:
        d=boot[:,i]-boot[:,j]
        pairs[ARMS[i]+"/"+ARMS[j]]=dict(delta=float(mean[i]-mean[j]),interval=np.quantile(d,[.025,.975]).tolist(),
                     improved=sum(r["scores"][i]>r["scores"][j] for r in rows),worsened=sum(r["scores"][i]<r["scores"][j] for r in rows))
    best=1+int(mean[1:].argmax());selected=ARMS[best] if mean[best]>=mean[0]+.01-1.e-12 else None
    league.write_locked(OUT/"selection.json",dict(selected=selected,order=ARMS,scores=dict(zip(ARMS,mean.tolist(),strict=True)),
               paired=pairs,by_opponent=by,fixtures=rows))
    print(mean,selected,flush=True)


def version(a,s):
    refs=[OUT/"control-lock.json",OUT/"selection.json",study.base.labels.games.OUT/"versions"/f"{study.PARENT}-{s}.json"]
    if a in ARMS[4:]:refs+=[OUT/"updated-lock.json",fit.path(s)]
    p=OUT/"versions"/f"{a}-{s}.json";league.write_locked(p,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs});return p


def benchmark(job):
    a,t=job
    if a=="parent":return study.base.labels.inc.ev.play(job)
    def factory(mode,s,own,foe,role,checkpoint=None):
        if role=="candidate":return policy(s,a,own,foe,{})
        return data.context.ORIGINAL(mode,s,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):league.play(t)


def screen(jobs):
    gate=study.exp.games.gate
    with patch.object(gate,"OUT",OUT),patch.object(gate,"ARM",data.read(OUT/"selection.json")["selected"]),patch.object(gate,"version",version),patch.object(gate,"play",benchmark):
        gate.screen(jobs)


def report():
    s=data.read(OUT/"selection.json");v=data.read(OUT/"verified.json");br=data.read(OUT/"branches.json")
    boards=data.read(OUT/"boards.json");count=data.read(OUT/"returns.json")["games"]
    states={k:int((RUN/f"{k}.status").read_text()) for k in ("lock","roots","smoke","end","fit","parity","controls","learners","select","screen")}
    assert all(x==0 for x in states.values())
    def ci(x,k):
        lo,hi=x["interval"];return f"{100*x[k]:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
    md=["# PPO proposals outside the original eight joint commands","",
      f"Each sampled board came from a fresh full game played by the frozen six-order incumbent. We obtained {sum(not r['validation'] for r in boards)} fitting boards and {sum(r['validation'] for r in boards)} roster-disjoint validation boards. We played {count:,} matched terminal continuations across the incumbent move, its two tail slots and four distinct outside proposals. Five full control transcripts and all their searched values reproduced the original planner.","",
      "| Policy | Weighted score on 128 full games | Difference vs incumbent, points [paired 95%] | New proposals played / turns offered |","|---|---:|---:|---:|"]
    for j,(arm,title) in enumerate(zip(ARMS,TITLES,strict=True)):
        changes=sum(r["audit"][j].get("outside_chosen",0) for r in s["fixtures"]);offered=sum(r["audit"][j].get("offered",0) for r in s["fixtures"])
        delta=ci(s["paired"][arm+"/"+ARMS[0]],"delta") if j else "Reference"
        md.append(f"| {title} | {s['scores'][arm]:.2%} | {delta} | {str(changes)+'/'+str(offered) if offered else '—'} |")
    for i,j,title in ((4,2,"Updating PPO with the normal final prior"),(5,3,"Updating PPO with simulated value alone"),(1,0,"Removing the final prior with the original shortlist")):
        md+=["",f"{title} changed full-game score by {ci(s['paired'][ARMS[i]+'/'+ARMS[j]],'delta')} points."]
    md+=["","| Single-board measure | Fitting boards, points [95%] | Held-out boards, points [95%] |","|---|---:|---:|"]
    for k,title in (("original_tail_headroom","Choose incumbent or one of two original tail slots on three draws, score on the other three"),
                   ("outside_headroom","Choose incumbent or one of four new PPO moves on three draws, score on the other three"),
                   ("trained_minus_initial","Updated versus initial PPO top proposal on independent terminal draws")):
        md.append(f"| {title} | {ci(br['fitting'][k],'mean')} | {ci(br['held'][k],'mean')} |")
    md+=["",f"The update changed membership of the two highest-ranked outside proposals on {br['held']['changed_top_two']['mean']:.2%} of held boards, weighted by opponent. For the policy comparison, two fitting draws and all six held draws were excluded from PPO fitting. The three-versus-three headroom diagnostic averages all twenty splits. The candidate pools differ in size.",
        "",f"The selected policy {s['selected']} scored {v['screen']['weighted_score']:.2%} on the 640-game league." if v["screen"] else "No challenger cleared the one-point margin for the 640-game league."]
    if v["confirmation"]:md+=["",f"The independent 1,280-game confirmation score was {v['confirmation']['weighted_score']:.2%}."]
    md+=["","[Protocol](protocol.md) · [Exact rosters and submitted fours](team-matrix.md) · [All paired full games](selection.json) · [Terminal training boards and commands](boards.json) · [Independent-draw results](branches.json) · [League audit](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    tab=["# Exact teams and submitted fours","","Roster positions in the first two slots are the leads.","","| Seed | Opponent | A ↔ B | Fours A / B with A playing | Fours B / A with B playing | Simulator seeds and seats |","|---:|---|---|---|---|---|"]
    rows=s["fixtures"]
    for i in range(len(rows)//2):
        a,b=sorted([r for r in rows if r["index"]==i],key=lambda r:r["direction"])
        tab.append(f"| {a['seed']} | {a['op']} | {Path(a['own']).stem} ↔ {Path(a['foe']).stem} | {a['lineup']} / {a['opp_lineup']} | {b['lineup']} / {b['opp_lineup']} | {a['seat']} {a['sim']} / {b['seat']} {b['sim']} |")
    tab+=["","| Roster | 1 | 2 | 3 | 4 | 5 | 6 |","|---|---|---|---|---|---|---|"]
    for t in sorted({r[k] for r in rows for k in ("own","foe")}):tab.append("| "+" | ".join([Path(t).stem,*names(t)])+" |")
    (OUT/"team-matrix.md").write_text("\n".join(tab)+"\n")
    league.write_locked(OUT/"audit.json",dict(stages=states,terminal=count,full_games=len(rows)*len(ARMS),seeds=list(data.SEEDS)))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("parity","controls","learners","select","screen","report"));p.add_argument("--jobs",type=int,default=34)
    a=p.parse_args();data.init()
    if a.stage=="parity":parity(a.jobs)
    elif a.stage in ("controls","learners"):games(ARMS[:4] if a.stage=="controls" else ARMS[4:],a.jobs)
    elif a.stage=="select":select()
    elif a.stage=="screen":screen(a.jobs)
    else:report()

