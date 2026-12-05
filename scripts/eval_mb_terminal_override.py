"""Verify paired terminal improvement and full-game scores with frozen league gates."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import eval_mb_actor_first_joint_ppo as prior
import train_mb_terminal_override as fit
from report_mb_belief_team_matrix import names

study = fit.study
s,data,league,OUT,RUN,ARMS = study.s,study.data,study.league,study.OUT,study.RUN,study.ARMS


def policy(seed,arm,own,foe,audit):
    if arm in ARMS[:2]:
        return study.parent.policy(seed,arm,3,own,foe,audit)
    actor = study.parent.frozen(seed,study.PPO,3)
    gate = fit.frozen(seed,arm)
    def score(examples,shared):
        lp,v = actor(examples,shared)
        assert len(examples)==1
        k = int(lp[0].argmax())
        audit["final_choices"] = audit.get("final_choices",0)+1
        if k:
            audit["gate_offers"] = audit.get("gate_offers",0)+1
            execute = bool(gate([fit.pack(examples[0],k)])[0]>0)
            audit["gate_accepted"] = audit.get("gate_accepted",0)+int(execute)
            if not execute:k=0
        chosen = torch.full_like(lp,-1)
        chosen[0,k]=0
        return chosen,v
    with patch.object(study.parent,"frozen",lambda *args:score):
        return study.parent.policy(seed,study.PPO,3,own,foe,audit)


def path(r,a):
    return RUN/"games"/a/f"{r['index']}-{r['direction']}.json"


def game(job):
    runner = s.old.exp.games
    with patch.object(runner,"RUN",RUN),patch.object(runner,"policy",policy):
        runner.game(job)


def games(baseline,jobs):
    arms = ARMS[:2] if baseline else ARMS[2:]
    files = [Path(__file__),OUT/"inputs.json"]
    if not baseline:
        files += [Path(fit.__file__),*[fit.path(k,a) for a in arms for k in data.SEEDS]]
    league.write_locked(OUT/("control-lock.json" if baseline else "game-lock.json"),
                        {str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files})
    tasks = [(r,a) for r in data.read(OUT/"inputs.json")["matrix"] for a in arms if not path(r,a).exists()]
    order = np.random.default_rng(862573).permutation(len(tasks))
    s.old.exp.pool(game,[tasks[j] for j in order],jobs)


@torch.no_grad()
def branch_report():
    boards = [r for r in data.read(OUT/"boards.json") if r["board"] and r["validation"]]
    returns = {(r["index"],r["draw"]):r for r in data.read(OUT/"returns.json")["rows"]}
    values = []
    rows = []
    for r in boards:
        b = data.load_gzip(study.rootfile(r["index"]))["board"]
        x = fit.pack(b["example"],b["challenger"])
        q = np.array([returns[r["index"],d]["scores"] for d in range(8)])
        choices = [0,1,*[int(fit.frozen(r["seed"],a)([x])[0]>0) for a in ARMS[2:]]]
        # Select from four draws; verify on the other four, then swap halves.
        halves = [q[:4].mean(0),q[4:].mean(0)]
        trial = np.mean([halves[1][int(halves[0].argmax())]-halves[1][0],
                         halves[0][int(halves[1].argmax())]-halves[0][0]])
        gain = q.mean(0)[choices]-q[:,0].mean()
        rows.append(dict(index=r["index"],seed=r["seed"],op=r["op"],choices=choices,paired=q.tolist()))
        values.append([*gain,trial])
    values = np.asarray(values)
    weights = data.read(league.OUT/"weights.json")["weights"]
    point = np.zeros(5)
    boot = np.zeros((12000,5))
    rng = np.random.default_rng(390150)
    for op,w in weights.items():
        v = values[[r["op"]==op for r in boards]]
        assert len(v)
        point += w*v.mean(0)
        boot += w*v[rng.integers(len(v),size=(len(boot),len(v)))].mean(1)
    league.write_locked(OUT/"validation.json",dict(order=[*ARMS,"independent_half_draws"],gain=point.tolist(),
                  ci=np.quantile(boot,[.025,.975],axis=0).T.tolist(),rows=rows))


def select():
    with patch.object(prior,"OUT",OUT),patch.object(prior,"ARMS",ARMS),patch.object(prior,"path",path):
        prior.select()


def version(arm,seed):
    dest = OUT/"versions"/f"{arm}-{seed}.json"
    refs = [OUT/"game-lock.json",OUT/"selection.json",fit.path(seed,arm)]
    league.write_locked(dest,{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    return dest


def benchmark(job):
    arm,t = job
    if arm=="parent":return s.old.base.labels.inc.ev.play(job)
    def factory(mode,seed,own,foe,role,checkpoint=None):
        if role=="candidate":return policy(seed,arm,own,foe,{})
        return data.context.ORIGINAL(mode,seed,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):league.play(t)


def screen(jobs):
    panel = prior.panel
    with patch.object(panel,"OUT",OUT),patch.object(panel,"version",version),patch.object(panel,"benchmark",benchmark):
        panel.screen(jobs)
    chosen = data.read(OUT/"selection.json")["selected"]
    if chosen:
        e = panel.league_eval
        league.write_locked(OUT/"against-slot-average.json",e.compare(e.label(study.FIXED),e.label(chosen),"screen",list(data.SEEDS)))


def report():
    for key in ("lock","roots","end","fit","baseline","games","select","branches","screen"):
        assert int((RUN/(key+".status")).read_text())==0,key
    sel = data.read(OUT/"selection.json")
    val = data.read(OUT/"validation.json")
    verified = data.read(OUT/"verified.json")
    boards = data.read(OUT/"boards.json")
    counts = [sum(r["board"] is not None for r in boards if r["validation"]==v) for v in (False,True)]
    games = data.read(OUT/"returns.json")["games"]
    md = ["# When PPO and search disagree on a doubles move","",
        f"Search and the fully trained PPO actor proposed different move pairs in {counts[0]} of 320 fitting games and {counts[1]} of 80 held-out games. We sampled one disagreement per such game and played {games:,} native terminal continuations. Both learners used the same outcomes. The two allied Pokémon were scored and moved together. BC chose the opening four for every player.","",
        "| Final joint-order policy | Held-board change vs search, points [95%] | Full games from preview | Full-game change vs search, points [95%] | PPO orders accepted/offered |",
        "|---|---:|---:|---:|---:|"]
    def fmt(p,ci):
        return f"{100*p:+.2f} [{100*ci[0]:+.2f}, {100*ci[1]:+.2f}]"
    for i,(a,title) in enumerate(zip(ARMS,("Slot-averaged search","Always take shared PPO","Public-feature override","Transformer override"),strict=True)):
        diff = sel["paired"].get(a+"/"+study.FIXED)
        metric = fmt(diff["delta"],diff["interval"]) if diff else "—"
        q = [r["audit"][i] for r in sel["fixtures"]]
        count = f"{sum(x.get('gate_accepted',0) for x in q)}/{sum(x.get('gate_offers',0) for x in q)}" if i>=2 else "—"
        md.append(f"| {title} | {fmt(val['gain'][i],val['ci'][i])} | {sel['scores'][a]:.2%} | {metric} | {count} |")
    md += ["",f"Choosing the winning order on four continuations and testing it on four independent continuations changed the held-board score by {fmt(val['gain'][4],val['ci'][4])} points. This measures repeatable advantage on sampled disagreement states. The 128 full games weight fixtures by the locked league opponent mix and include games with no disagreement.",
    "",f"Selected for the 640-game league: {sel['selected'] or 'neither challenger'}.",
    "",f"Frozen league: {verified['screen']['weighted_score']:.2%}." if verified["screen"] else "",
    f"Independent 1,280 games: {verified['confirmation']['weighted_score']:.2%}." if verified["confirmation"] else "",
    "[Locked protocol](protocol.md) · [Every original roll-in roster and chosen four](boards.json) · [Independent branches](validation.json) · [Matched full games](selection.json) · [Team matrix](team-matrix.md) · [League status](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    matrix = ["# Exact full-game matchups","","Every policy played each row with the same two rosters, native preview and simulator seed. The first two slots in each four are the leads.","",
              "| Model seed | Opponent | Our six | Their six | Our four | Their four | Seat | Battle seed |","|---:|---|---|---|---|---|---|---:|"]
    for r in sel["fixtures"]:
        matrix.append(f"| {r['seed']} | {r['op']} | {Path(r['own']).stem} | {Path(r['foe']).stem} | {r['lineup']} | {r['opp_lineup']} | {r['seat']} | {r['sim']} |")
    matrix += ["","| Roster | 1 | 2 | 3 | 4 | 5 | 6 |","|---|---|---|---|---|---|---|"]
    for t in sorted({r[k] for r in sel["fixtures"] for k in ("own","foe")}):
        matrix.append("| "+" | ".join([Path(t).stem,*names(t)])+" |")
    (OUT/"team-matrix.md").write_text("\n".join(matrix)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=("baseline","games","select","branches","screen","report"))
    p.add_argument("--jobs",type=int,default=32)
    a = p.parse_args()
    data.init()
    if a.stage in ("baseline","games"):games(a.stage=="baseline",a.jobs)
    elif a.stage=="select":select()
    elif a.stage=="branches":branch_report()
    elif a.stage=="screen":screen(a.jobs)
    else:report()

