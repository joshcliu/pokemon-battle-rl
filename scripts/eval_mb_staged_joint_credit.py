"""Test the two directions of credit assignment in full games from preview."""
import argparse
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

import eval_mb_contextual_move_critic as prior
import train_mb_staged_joint_credit as train

study,c,data,league,s=train.study,train.c,train.data,train.league,train.s
OUT,RUN,ARMS=study.OUT,study.RUN,train.ARMS
TITLES=("Original search","Independent heads","Credit to proposer","Feedback to chooser","Both directions")
ev=prior.ev.ev


def held():
    rows=[]
    props,critics=train.heads()
    for r in data.read(c.OUT/"held-boards.json"):
        i=r["index"];gains=np.zeros(5);physical=[];decisions=[]
        if r["eligible"]:
            b=data.load_gzip(study.rootpath(i))
            q=study.payoff(i).mean(0)
            x=np.concatenate((b["public"],b["latent"]),axis=-1)
            physical=[b["actions"][0][0]]
            decisions=[[0,0]]
            for j,arm in enumerate(ARMS[1:],1):
                pi,ci=train.components(arm)
                menu=train.proposal_choice(b["p"],props[pi])
                move=int(train.chosen(x[menu],b["prior"][menu],critics[ci]))
                physical.append(b["actions"][menu][move]);decisions.append([menu,move])
                gains[j]=q[menu,move]-q[0,0]
        rows.append(dict(r,gains=gains.tolist(),physical=physical,decisions=decisions))
    weights=data.read(league.OUT/"weights.json")["weights"]
    point=np.zeros(5);boots=np.zeros((16000,5))
    rng=np.random.default_rng(9770431)
    for op,w in weights.items():
        x=np.array([r["gains"] for r in rows if r["op"]==op])
        point+=w*x.mean(0);boots+=w*x[rng.integers(len(x),size=(len(boots),len(x)))].mean(1)
    effects={a:dict(delta=v,interval=np.quantile(boots[:,j],[.025,.975]).tolist()) for j,(a,v) in enumerate(zip(ARMS,point,strict=True))}
    league.write_locked(OUT/"held.json",dict(rows=rows,effects=effects))


def path(r,arm):
    if arm==c.BASE:return prior.path(r,arm)
    return RUN/"games"/arm/f"{r['index']}-{r['direction']}.json"


def game(job):
    runner=s.old.exp.games
    with patch.object(runner,"RUN",RUN),patch.object(runner,"policy",train.policy):runner.game(job)


def games(jobs):
    matrix=data.read(OUT/"inputs.json")["matrix"]
    league.write_locked(OUT/"games-lock.json",study.manifest([OUT/"heads.json",OUT/"inputs.json",Path(__file__),Path(train.__file__)]))
    tasks=[(r,a) for r in matrix for a in ARMS[1:] if not path(r,a).exists()]
    rng=np.random.default_rng(31307556)
    s.old.exp.pool(game,[tasks[i] for i in rng.permutation(len(tasks))],jobs)


def select():
    cfg=data.read(OUT/"inputs.json");rows=[]
    for r in cfg["matrix"]:
        g=[data.read(path(r,a)) for a in ARMS]
        assert all(all(v[k]==z for k,z in r.items()) and v["lineup"]==g[0]["lineup"] and v["opp_lineup"]==g[0]["opp_lineup"] for v in g)
        rows.append(dict(**r,lineup=g[0]["lineup"],opp_lineup=g[0]["opp_lineup"],
                         scores=[z["score"] for z in g],audits=[z["audit"] for z in g],digests=[z["digest"] for z in g]))
    weights=data.read(league.OUT/"weights.json")["weights"]
    result=ev.statistics(rows,ARMS,weights)
    contrast=[dict(r,scores=[0.,r["scores"][4]-r["scores"][3]-r["scores"][2]+r["scores"][1]]) for r in rows]
    result["interaction"]=ev.statistics(contrast,("zero","interaction"),weights)["paired"]["interaction/zero"]
    scores=result["scores"];panels=np.array(result["panels"])
    ok=(data.read(OUT/"held.json")["effects"][ARMS[4]]["delta"]>0 and scores[ARMS[4]]>scores[ARMS[1]]+1e-12
        and scores[ARMS[4]]>=scores[c.BASE]+.01-1e-12 and np.all(panels[:,4]>=panels[:,0]-1e-12))
    result["selected"]=ARMS[4] if ok else None
    league.write_locked(OUT/"selection.json",result)


def version(arm,k):
    dest=OUT/"versions"/f"{arm}-{k}.json"
    league.write_locked(dest,study.manifest([OUT/"selection.json",OUT/"games-lock.json",OUT/"inputs.json",OUT/"heads.json",OUT/"held.json"]))
    return dest


def benchmark(job):
    module=ev.previous.old.previous.onpolicy
    with patch.object(module,"policy",train.policy):module.benchmark(job)


def screen(jobs):
    driver=ev.previous.old.previous
    with patch.object(driver,"OUT",OUT),patch.object(driver,"version",version),patch.object(driver,"benchmark",benchmark):
        driver.screen(jobs)


def report():
    for stage in ("lock","roots","endings","fit","held-test","games","select","screen"):
        assert (RUN/(stage+".status")).read_text().strip()=="0"
    cfg=data.read(OUT/"inputs.json")
    for manifest in (cfg["hashes"],data.read(OUT/"fit-lock.json"),data.read(OUT/"games-lock.json")):
        assert all(league.v1.filehash(data.ROOT/f)==sha for f,sha in manifest.items())
    weights=data.read(league.OUT/"weights.json")["weights"]
    result=data.read(OUT/"selection.json");h=data.read(OUT/"held.json");f=data.read(OUT/"training.json");extra=data.read(OUT/"endings.json")
    for j,arm in enumerate(ARMS):
        rec=[data.read(path(r,arm)) for r in cfg["matrix"]]
        assert all(v["score"]==r["scores"][j] and v["digest"]==r["digests"][j] for v,r in zip(rec,result["fixtures"],strict=True))
        weighted=sum(w*np.mean([v["score"] for v in rec if v["op"]==op]) for op,w in weights.items())
        np.testing.assert_allclose(weighted,result["scores"][arm],atol=1e-12,rtol=0)
    official=ev.official(sys.modules[__name__],result["selected"],weights)
    league.write_locked(OUT/"recount.json",dict(scores=result["scores"],official=official))
    with patch.object(prior,"OUT",OUT):
        # The shared fixtures have identical native previews. Write the complete roster index from their verified rows.
        training=data.read(c.OUT/"training-boards.json")
        with patch.object(prior.data,"read",wraps=data.read) as reader:
            original=reader._mock_wraps
            reader.side_effect=lambda file: training if file==OUT/"training-boards.json" else original(file)
            prior.team_matrix(cfg,h,result)
    md=["# Does passing terminal credit both ways improve joint training?","",
        f"The first chooser saw {f['new_boards']} training positions. On a disjoint bank of {f['archive']} three-shortlist positions it changed the selected move on {f['first_overrides']} of 384 menus. On {f['changed_target_menus']} menus this changed the proposer's measured return target. Independent and coupled proposers selected different shortlists on {f['different_fitted_proposals']} of the 128 fitting boards. Out-of-fold coupled proposer visits across the three shortlists were {f['out_of_fold_shortlist_visits']}.","",
        "| Training | Single-turn gain vs search, points [95%] | First 128 | Second 128 | Pooled | Full-game change vs search, points [95%] | Changed shortlists / opportunities | Final overrides / opportunities |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for j,a in enumerate(ARMS):
        z=result["paired"].get(a+"/"+c.BASE)
        tot=lambda key:sum(r["audits"][j].get(key,0) for r in result["fixtures"])
        md.append(f"| {TITLES[j]} | {ev.display(h['effects'][a])} | {result['panels'][0][j]:.2%} | {result['panels'][1][j]:.2%} | {result['scores'][a]:.2%} | {ev.display(z) if z else 'Reference'} | {tot('proposal_changes')} / {tot('offers')} | {tot('chooser_changes')} / {tot('chooser_offers')} |")
    md+=["",f"Both directions versus independently trained heads changed full-game score by {ev.display(result['paired'][ARMS[4]+'/'+ARMS[1]])} points. The factorial interaction was {ev.display(result['interaction'])} points. Intervals use a paired team-pair bootstrap within opponent and half. The full-game panel was shared prospectively with the fixed-proposer critic study.","",
        f"The single-turn test used {extra['eligible']} eligible positions in 80 separate games, with six matched terminal draws per distinct physical order. It reused {extra['original']} previously measured endings. It ran {extra['new_and_checks']} additional endings, including {extra['checks']} matched replay checks. The two fully trained players submitted different physical orders on {sum(r['eligible'] and r['physical'][1]!=r['physical'][4] for r in h['rows'])} positions. No-eligible-turn games contribute zero.","",
        f"The registered promotion decision was **{result['selected'] or 'no candidate advanced'}**.","",
        "| Opponent | Original | Independent | Credit to proposer | Feedback to chooser | Both |","|---|---:|---:|---:|---:|---:|"]
    for op,vals in result["by_opponent"].items():md.append("| "+op+" | "+" | ".join(f"{v:.2%}" for v in np.mean(vals,axis=0))+" |")
    for key,z in official.items():md+=["",f"The {key} result was {z['score']:.2%} on {z['games']:,} frozen games. [Official team matrix]({key}-team-matrix.md)"]
    md+=["","[Registered design](protocol.md) · [All team assignments and submitted fours](teams.md) · [Paired full-game results](selection.json) · [Single-turn choices](held.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n");print("\n".join(md),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("held","games","select","screen","report"));ap.add_argument("--jobs",type=int,default=32)
    a=ap.parse_args();data.init()
    if a.stage=="games":games(a.jobs)
    elif a.stage=="screen":screen(a.jobs)
    else:{"held":held,"select":select,"report":report}[a.stage]()

