"""Score rollout allocation in full games and on independent terminal continuations."""
import argparse
from pathlib import Path
from unittest.mock import patch
import numpy as np

import eval_mb_interaction_prioritized_heads as previous
import mb_rollout_precision as study
from report_mb_belief_team_matrix import names
from report_mb_onpolicy_search_studies import official

data,league,OUT,RUN,ARMS=study.data,study.league,study.OUT,study.RUN,study.ARMS
TITLES=("Original proposer and search","256 boards, 3 draws","64 boards, 3 draws",
        "64 boards, 12 draws, both heads","64 boards, 12 draws, proposer alone")


def path(r,arm):
    return RUN/"games"/arm/f"{r['index']}-{r['direction']}.json"


def game(job):
    runner=study.s.old.exp.games
    with patch.object(runner,"RUN",RUN),patch.object(runner,"policy",study.policy):
        runner.game(job)


def games(controls,jobs):
    arms=ARMS[:3] if controls else ARMS[3:]
    files=[OUT/"inputs.json",Path(__file__),Path(study.__file__)]
    files.extend(study.modelpath(study.LOW if controls else study.DEEP,k) for k in data.SEEDS)
    league.write_locked(OUT/("control-lock.json" if controls else "game-lock.json"),
                        {str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files})
    todo=[(r,a) for r in data.read(OUT/"inputs.json")["matrix"] for a in arms if not path(r,a).exists()]
    rng=np.random.default_rng(128158)
    study.s.old.exp.pool(game,[todo[i] for i in rng.permutation(len(todo))],jobs)


def statistics(rows,arms,weights):
    scores=np.zeros((2,len(arms)));boot=np.zeros((2,16000,len(arms)))
    by={};rng=np.random.default_rng(7234630)
    for panel in (0,1):
        for op,w in weights.items():
            group=[r for r in rows if r["panel"]==panel and r["op"]==op]
            pairs=[]
            for i in sorted({r["index"] for r in group}):
                a,b=sorted((r for r in group if r["index"]==i),key=lambda r:r["direction"])
                assert (a["seed"],a["own"],a["foe"])==(b["seed"],b["foe"],b["own"])
                pairs.append(np.mean([a["scores"],b["scores"]],axis=0))
            x=np.asarray(pairs)
            scores[panel]+=w*x.mean(0);by.setdefault(op,[]).append(x.mean(0).tolist())
            boot[panel]+=w*x[rng.integers(len(x),size=(boot.shape[1],len(x)))].mean(1)
    rate=scores.mean(0); samples=boot.mean(0)
    paired={}
    for i,a in enumerate(arms):
        for j,b in enumerate(arms[:i]):
            paired[a+"/"+b]=dict(delta=rate[i]-rate[j],interval=np.quantile(samples[:,i]-samples[:,j],[.025,.975]).tolist(),
                improved=sum(r["scores"][i]>r["scores"][j] for r in rows),worsened=sum(r["scores"][i]<r["scores"][j] for r in rows))
    return dict(scores=dict(zip(arms,rate.tolist(),strict=True)),panels=scores.tolist(),paired=paired,by_opponent=by,fixtures=rows)


def select():
    rows=[]
    for r in data.read(OUT/"inputs.json")["matrix"]:
        games=[data.read(path(r,a)) for a in ARMS]
        assert all(all(g[k]==v for k,v in r.items()) and g["lineup"]==games[0]["lineup"] and g["opp_lineup"]==games[0]["opp_lineup"] for g in games)
        rows.append(dict(**r,lineup=games[0]["lineup"],opp_lineup=games[0]["opp_lineup"],scores=[g["score"] for g in games],
                         digests=[g["digest"] for g in games],audits=[g["audit"] for g in games]))
    result=statistics(rows,ARMS,data.read(league.OUT/"weights.json")["weights"])
    rates=result["scores"];panels=np.asarray(result["panels"])
    qualified=[a for i,a in enumerate(ARMS) if i in (3,4) and rates[a]>=max(rates[ARMS[0]],rates[ARMS[1]])+.01-1e-12 and np.all(panels[:,i]>=panels[:,0]-1e-12)]
    result["selected"]=max(qualified,key=rates.get) if qualified else None
    league.write_locked(OUT/"selection.json",result)


def version(arm,k):
    files=[OUT/"selection.json",OUT/"game-lock.json",study.modelpath(study.DEEP,k)]
    dest=OUT/"versions"/f"{arm}-{k}.json"
    league.write_locked(dest,{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files})
    return dest


def benchmark(job):
    with patch.object(previous.old.previous.onpolicy,"policy",study.policy):
        previous.old.previous.onpolicy.benchmark(job)


def screen(jobs):
    driver=previous.old.previous
    with patch.object(driver,"OUT",OUT),patch.object(driver,"benchmark",benchmark),patch.object(driver,"version",version):
        driver.screen(jobs)


def diagnostic():
    rows=[]
    for r in data.read(OUT/"inputs.json")["training"]:
        i=r["index"];b=data.load_gzip(study.broad.fit_board(i))
        low=np.asarray(data.read(study.broad.fit_target(i))["draws"]).mean(0)
        deep=np.asarray(data.read(study.targets(i))["draws"]).mean(0)
        held=np.asarray([data.read(study.drawpath(i,d))["scores"] for d in study.HOLD]).mean(0)
        pairs=[tuple(a) for menu in b["actions"] for a in menu]
        ids=[pairs.index(a) for a in dict.fromkeys(pairs)]
        ref=held[0,0]
        values=[];orders=[]
        for state,arm in ((None,study.BASE),(study.broad.OUT/"models"/f"{study.previous.JOINT}-{r['seed']}.json",study.WIDE),
                          (study.modelpath(study.LOW,r["seed"]),study.LOW),(study.modelpath(study.DEEP,r["seed"]),study.DEEP)):
            if state is None:
                j=k=0
            else:
                model=data.read(state)
                j=int((study.pilot.old.LOG_PRIOR+b["p"]@np.array(model["proposal"],np.float32)).argmax())
                k=int(tuple(b["actions"][j][0])!=tuple(b["actions"][j][1]) and study.previous.KEEP[1]+b["c"][j]@np.array(model["chooser"],np.float32)>study.previous.KEEP[0])
            orders.append(pairs[2*j+k]);values.append(float(held[j,k]-ref))
        noise=[]
        for q in (low,deep):
            best=ids[int(q.ravel()[ids].argmax())]
            values.append(float(held.ravel()[best]-ref))
            x=(q.ravel()[ids]-q[0,0])-(held.ravel()[ids]-ref)
            noise.append(float(np.mean(np.abs(x))))
        rows.append(dict(index=i,seed=r["seed"],op=r["op"],own=r["own"],foe=r["foe"],orders=orders,values=values,mae=noise))
    rng=np.random.default_rng(71435158);point=np.zeros(8);boot=np.zeros((16000,8))
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        x=np.array([r["values"]+r["mae"] for r in rows if r["op"]==op])
        point+=w*x.mean(0);boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    def contrast(i,j):
        return dict(delta=point[i]-point[j],interval=np.quantile(boot[:,i]-boot[:,j],[.025,.975]).tolist())
    league.write_locked(OUT/"repeatability.json",dict(fixtures=rows,means=point.tolist(),oracle=contrast(5,4),policy=contrast(3,2),mae=contrast(7,6)))


def display(v):
    lo,hi=v["interval"]
    return f"{100*v['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"


def report():
    assert all((RUN/(k+".status")).read_text().strip()=="0" for k in ("lock","parity","training","held","fit-low","fit-deep","controls","games","select","screen","audit"))
    spec=data.read(OUT/"inputs.json");v=data.read(OUT/"selection.json");audit=data.read(OUT/"repeatability.json")
    weights=data.read(league.OUT/"weights.json")["weights"]
    for p in ("control-lock.json","game-lock.json","inputs.json"):
        source=data.read(OUT/p)
        refs=source["hashes"] if p=="inputs.json" else source
        assert all(league.v1.filehash(data.ROOT/f)==h for f,h in refs.items())
    for i,a in enumerate(ARMS):
        rows=[data.read(path(r,a)) for r in spec["matrix"]]
        scores=[sum(w*np.mean([r["score"] for r in rows if r["op"]==op and r["panel"]==p]) for op,w in weights.items()) for p in (0,1)]
        np.testing.assert_allclose(scores,np.asarray(v["panels"])[:,i],rtol=0,atol=1e-12)
        np.testing.assert_allclose(np.mean(scores),v["scores"][a],rtol=0,atol=1e-12)
    import sys
    panel=official(sys.modules[__name__],v["selected"],weights)
    league.write_locked(OUT/"recount.json",dict(scores=v["scores"],official=panel))
    md=["# A fixed budget for more training boards or more draws per move","",
        "The wide and high-precision players each used exactly 2,175 native terminal outcomes. The 64-board treatment reused 543 of those outcomes from the wide control and added 1,632. Each distinct move got twelve draws except on one three-command board, where a thirteenth draw used the remaining three games. The 64-board control used the same positions and only the first three draws. The two trainable heads sit above the same frozen PPO transformer.", "",
        "| Player | First 128 | Second 128 | Pooled weighted score | Change vs original, points [paired 95%] |","|---|---:|---:|---:|---:|"]
    for i,(a,title) in enumerate(zip(ARMS,TITLES,strict=True)):
        change=v["paired"].get(a+"/"+study.BASE)
        md.append(f"| {title} | {v['panels'][0][i]:.2%} | {v['panels'][1][i]:.2%} | {v['scores'][a]:.2%} | {display(change) if change else 'Reference'} |")
    md+=["","| Controlled difference | Weighted points [paired 95%] |","|---|---:|"]
    for a,b,title in ((study.DEEP,study.WIDE,"Precision versus breadth at equal budget"),(study.DEEP,study.LOW,"Extra draws on the same 64 boards"),
                      (study.PROPOSER,study.DEEP,"Delegating the final choice to the unchanged search")):
        md.append(f"| {title} | {display(v['paired'][a+'/'+b])} |")
    md+=["",f"Six independent draws per distinct move supplied {data.read(OUT/'held-counts.json')['games']:,} diagnostic terminal games. On the same fitting boards, selecting the best observed order from twelve draws versus three changed the held-draw gain by {display(audit['oracle'])} points. The corresponding change using the learned public policies was {display(audit['policy'])} points. These are same-board repeatability estimates. Generalization is measured in the full games above.", "",
         f"The validation panels used 128 distinct unordered pairs from the 58 validation teams. {spec['new_pairs']} pairs were new across recorded study inputs. The other {128-spec['new_pairs']} were sampled with a new opponent/seed assignment. All cases used fresh battle seeds. The original 32 development and 16 final-reserve rosters were excluded. All five players used the same native BC preview, four checkpoint seeds, fixed opponents and eight-candidate, eight-world, three-turn search.", "",
         f"The locked selection decision was {v['selected'] or 'no candidate advanced'}."]
    for key,z in panel.items():
        md.append(f"The {key} score was {z['score']:.2%} on {z['games']} games ({z['wins']} wins, {z['draws']} draws and {z['losses']} losses).")
    md+=["","[All fitting and evaluation teams, submitted fours and simulator seeds](teams.md) · [Study protocol](protocol.md) · [Matched effects](selection.json) · [Independent native endings](repeatability.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    matrix=["# Teams and native fours", "", "The first two numbered slots lead. The last two come in back.", "",
            "| Schedule | Seed | Opponent | Our six | Opposing six | Our four | Opposing four | Seat | Battle seed |",
            "|---|---:|---|---|---|---|---|---|---:|"]
    narrow={r["index"] for r in spec["training"]};allrows=[]
    for r in data.read(study.broad.OUT/"inputs.json")["training"]:
        allrows.append(("Broad and narrow fitting" if r["index"] in narrow else "Broad fitting",r))
    allrows.extend((f"Evaluation {r['panel']+1}",r) for r in v["fixtures"])
    for title,r in allrows:
        matrix.append(f"| {title} | {r['seed']} | {r['op']} | {Path(r['own']).stem} | {Path(r['foe']).stem} | {r['lineup']} | {r['opp_lineup']} | {r['seat']} | {r['sim']} |")
    matrix+=["","| Team | 1 | 2 | 3 | 4 | 5 | 6 |","|---|---|---|---|---|---|---|"]
    for f in sorted({r[k] for _,r in allrows for k in ("own","foe")}):
        matrix.append("| "+" | ".join([Path(f).stem,*names(f)])+" |")
    (OUT/"teams.md").write_text("\n".join(matrix)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("controls","games","select","screen","audit","report"))
    p.add_argument("--jobs",type=int,default=36)
    arg=p.parse_args()
    data.init()
    if arg.stage in ("controls","games"):
        games(arg.stage=="controls",arg.jobs)
    elif arg.stage=="screen":
        screen(arg.jobs)
    else:
        {"select":select,"audit":diagnostic,"report":report}[arg.stage]()

