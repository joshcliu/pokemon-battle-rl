"""Compare a two-command terminal chooser against matched forecasters and random acceptance."""
import argparse
from pathlib import Path
from unittest.mock import patch
import numpy as np

import train_mb_public_proposal_chooser as train
from report_mb_belief_team_matrix import names

study,data,league=train.study,train.data,train.league
OUT,RUN=study.OUT,study.RUN
A,B=study.FROZEN,study.UPDATED
G,J,R="publicpairchooser","publicpairandforecast","publicpairrandom"
ARMS=(A,B,G,J,study.old.BOTH,R)
TITLES=("Frozen policy","Forecast update alone","Public chooser with frozen forecast","Public chooser with updated forecast","Unrestricted actor with updated forecast","Random acceptance with updated forecast")


def policy(s,arm,own,foe,audit):
    if arm in (A,B):return study.previous.reply.policy(s,arm,own,foe,audit)
    if arm==study.old.BOTH:return study.previous.policy(s,arm,own,foe,audit)
    assert arm in (G,J,R)
    fore=A if arm==G else B
    ordinary=study.previous.reply.policy(s,fore,own,foe,audit);m=train.model(s)
    def act(match,view,raw):
        def choose(*args):
            res,rec=study.labels.games.study.search.capture(*args)
            if rec is None:return res
            i,j,extra=study.proposal(rec,view,s,fore)
            assert rec["actions"][i]==res["action"]
            if extra is None:return res
            audit["offered"]=audit.get("offered",0)+1
            if arm==R:
                public={k:v[0].detach().cpu().numpy() for k,v in raw.items()}
                u=int.from_bytes(study.key("random-accept",s,data.old.digest(public))[:6],"big")/2**48
                take=u<m["training_acceptance"]
            else:take=train.accepts(train.predict(m,extra["x"]),m["cut"])
            audit["accepted"]=audit.get("accepted",0)+int(take)
            return dict(res,action=rec["actions"][j if take else i])
        with patch.object(league,"plan",choose):return ordinary(match,view,raw)
    return act


def path(r,arm):return RUN/"games"/arm/f"{r['index']}-{r['direction']}.json"


def game(t):
    with patch.object(study.exp.games,"RUN",RUN),patch.object(study.exp.games,"policy",policy):
        study.exp.games.game(t)


def games(controls,jobs):
    arms=(A,B,study.old.BOTH) if controls else (G,J,R)
    files=[Path(__file__),OUT/"inputs.json",study.old.OUT/"game-lock.json"]
    if not controls:files+=[OUT/"fitting.json",OUT/"branches.json",*[train.filename(s) for s in data.SEEDS]]
    league.write_locked(OUT/("controls-lock.json" if controls else "challenger-lock.json"),{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files})
    matrix=data.read(OUT/"inputs.json")["matrix"]
    todo=[(r,a) for r in matrix for a in arms if not path(r,a).exists()]
    idx=np.random.default_rng(812431).permutation(len(todo));study.exp.pool(game,[todo[i] for i in idx],jobs)


def select():
    rows=[]
    for r in data.read(OUT/"inputs.json")["matrix"]:
        g=[data.read(path(r,a)) for a in ARMS]
        assert all(x[k]==g[0][k] for x in g for k in (*r,"lineup","opp_lineup"))
        cut=train.model(r["seed"])["cut"]
        if cut=="never":assert g[0]["digest"]==g[2]["digest"] and g[1]["digest"]==g[3]["digest"]
        if cut=="always":assert g[3]["digest"]==g[4]["digest"]
        rows.append(dict(**r,lineup=g[0]["lineup"],opp_lineup=g[0]["opp_lineup"],scores=[x["score"] for x in g],
                     digests=[x["digest"] for x in g],audit=[x["audit"] for x in g]))
    values=np.zeros(6);draws=np.zeros((24000,6));by={};rng=np.random.default_rng(323570)
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        subset=[r for r in rows if r["op"]==op];pairs=[]
        for i in sorted({r["index"] for r in subset}):
            a,b=sorted((r for r in subset if r["index"]==i),key=lambda r:r["direction"])
            assert a["own"]==b["foe"] and a["foe"]==b["own"]
            pairs.append(np.mean([a["scores"],b["scores"]],0))
        x=np.array(pairs);by[op]=x.mean(0).tolist();values+=w*x.mean(0)
        draws+=w*x[rng.integers(len(x),size=(len(draws),len(x)))].mean(1)
    paired={}
    for i,j in ((2,0),(3,1),(2,1),(3,0),(3,4),(3,5),(4,1),(5,1)):
        delta=draws[:,i]-draws[:,j]
        paired[ARMS[i]+"/"+ARMS[j]]=dict(delta=float(values[i]-values[j]),interval=np.quantile(delta,[.025,.975]).tolist(),
                  improved=sum(r["scores"][i]>r["scores"][j] for r in rows),worsened=sum(r["scores"][i]<r["scores"][j] for r in rows))
    ok=[i for i in (2,3) if values[i]>=max(values[:2])+.01-1e-12 and (i!=3 or values[3]>values[5]+1e-12)]
    selected=ARMS[max(ok,key=lambda i:values[i])] if ok else None
    league.write_locked(OUT/"selection.json",dict(selected=selected,order=ARMS,scores=dict(zip(ARMS,values.tolist(),strict=True)),by_opponent=by,paired=paired,fixtures=rows))
    print(values,selected,flush=True)


def version(arm,s):
    refs=[OUT/"selection.json",OUT/"challenger-lock.json",train.filename(s),study.previous.checkpoint(s)]
    f=OUT/"versions"/f"{arm}-{s}.json"
    league.write_locked(f,{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs});return f


def bench(job):
    arm,t=job
    if arm=="parent":return study.labels.inc.ev.play(job)
    def factory(mode,s,own,foe,role,checkpoint=None):
        if role=="candidate":return policy(s,arm,own,foe,{})
        return data.context.ORIGINAL(mode,s,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):league.play(t)


def screen(jobs):
    gate=study.exp.games.gate
    with patch.object(gate,"OUT",OUT),patch.object(gate,"ARM",data.read(OUT/"selection.json")["selected"]),patch.object(gate,"version",version),patch.object(gate,"play",bench):
        gate.screen(jobs)


def report():
    s=data.read(OUT/"selection.json");v=data.read(OUT/"verified.json");br=data.read(OUT/"branches.json")
    boards=data.read(OUT/"boards.json");returns=data.read(OUT/"returns.json")
    counts={k:int((RUN/f"{k}.status").read_text()) for k in ("lock","roots","smoke","end","fit","controls","learners","select","screen")}
    assert all(i==0 for i in counts.values())
    def ci(d,key):
        lo,hi=d["interval"];return f"{100*d[key]:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
    md=["# Train on the two public proposals the policy can actually play","",
        f"From fresh games played by the incumbent and unrestricted actor, we sampled one disagreement per matchup, yielding {sum(not r['validation'] for r in boards)} fitting and {sum(r['validation'] for r in boards)} held-out positions. Both commands were publicly proposed before the opponent moved. We completed {returns['terminal_games']:,} matched continuations. Four of six draws on fitting matchups trained the chooser. Two further fitting draws and all six held-out draws measured transfer.","",
        "| Policy | Weighted score on 128 fresh full games | Accepted / offered changes |","|---|---:|---:|"]
    for j,(arm,title) in enumerate(zip(ARMS,TITLES,strict=True)):
        offers=sum(r["audit"][j].get("offered",0) for r in s["fixtures"])
        takes=sum(r["audit"][j].get("accepted",0) for r in s["fixtures"])
        rate=f"{takes}/{offers}" if offers else "—"
        md.append(f"| {title} | {s['scores'][arm]:.2%} | {rate} |")
    for new,old,title in ((G,A,"Training the chooser with the frozen forecast"),(J,B,"Training the chooser with the updated forecast"),(J,R,"Learned versus random acceptance with the updated forecast"),(J,study.old.BOTH,"Learned versus unrestricted acceptance with the updated forecast")):
        md+=["",f"{title} changed the full-game score by {ci(s['paired'][new+'/'+old],'delta')} points."]
    md+=["",f"On separate held-out boards, always accepting the proposal changed natural terminal score by {ci(br['unrestricted'],'mean')} points. The trained chooser changed it by {ci(br['trained'],'mean')} points and accepted {br['acceptance']['mean']:.2%} of proposed changes. The intervals resample matchups within the five opponents.","",
        "| Seed | Training-only cutoff | Cross-validated acceptance | Gain on two unused fitting draws |","|---:|---|---:|---:|"]
    for seed in data.SEEDS:
        m=train.model(seed)
        md.append(f"| {seed} | {m['cut']} | {m['training_acceptance']:.2%} | {100*m['unused_draw_gain']:+.2f} points |")
    md+=["",f"The promoted chooser scored {v['screen']['weighted_score']:.2%} on the 640-game league." if v["screen"] else "Neither chooser met the promotion criterion for the 640-game league."]
    if v["confirmation"]:md+=["",f"Independent 1,280-game confirmation scored {v['confirmation']['weighted_score']:.2%}."]
    md+=["","[Protocol](protocol.md) · [Exact full-game rosters, lineups and seeds](team-matrix.md) · [Training boards, both commands and fours](boards.json) · [Full-game outcomes](selection.json) · [Frozen league verification](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    table=["# Exact teams and lineups","","Numbers identify roster positions. The first two selected Pokémon are the leads.","","| Seed | Opponent | A ↔ B | Lineups A/B with A playing | Lineups B/A with B playing | Simulator seeds and seats |","|---:|---|---|---|---|---|"]
    rows=s["fixtures"]
    for i in range(len(rows)//2):
        a,b=sorted((r for r in rows if r["index"]==i),key=lambda r:r["direction"])
        table.append(f"| {a['seed']} | {a['op']} | {Path(a['own']).stem} ↔ {Path(a['foe']).stem} | {a['lineup']} / {a['opp_lineup']} | {b['lineup']} / {b['opp_lineup']} | {a['sim']} {a['seat']} / {b['sim']} {b['seat']} |")
    table+=["","| Roster | 1 | 2 | 3 | 4 | 5 | 6 |","|---|---|---|---|---|---|---|"]
    for t in sorted({r[k] for r in rows for k in ("own","foe")}):table.append("| "+" | ".join([Path(t).stem,*names(t)])+" |")
    (OUT/"team-matrix.md").write_text("\n".join(table)+"\n")
    league.write_locked(OUT/"audit.json",dict(statuses=counts,terminal=returns["terminal_games"],seeds=list(data.SEEDS),full_games=len(rows)*len(ARMS)))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("controls","learners","select","screen","report"));p.add_argument("--jobs",type=int,default=32)
    a=p.parse_args();data.init()
    if a.stage in ("controls","learners"):games(a.stage=="controls",a.jobs)
    elif a.stage=="select":select()
    elif a.stage=="screen":screen(a.jobs)
    else:report()

