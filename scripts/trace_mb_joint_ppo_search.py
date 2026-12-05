"""Replay the matched incumbent and PPO games to find where search absorbs an update."""
import argparse
import hashlib
import json
from unittest.mock import patch

import numpy as np
import torch

import eval_mb_natural_actor_ppo as ev
import resume_mb_actor_pass as recovery

study, data, league = ev.study, ev.data, ev.league
TRAINED = study.ARMS[1]


@torch.no_grad()
def trace(task):
    r, j = task
    dest = study.RUN / "search-traces" / f"{r['index']}-{j}.json"
    if dest.exists():
        return
    reference = data.read(ev.inc.trial_path("modalreply",r,j))
    traces = {}
    for arm in ("incumbent", TRAINED):
        choose = ev.policy(r["seed"],arm,0 if arm=="incumbent" else study.UPDATES,r["own"],r["foe"],"searched")
        m = data.Match()
        league.league_opponent(m,r["op"],r["own"],r["foe"])
        m.reset(r["own"],r["foe"],reference["sim"],r["seat"],preview="native")
        assert (m.lineup,m.opponent.lineup) == (reference["lineup"],reference["opp_lineup"])
        torch.manual_seed(reference["sim"]+700000000)
        decisions=[]
        while True:
            raw=m.obs()
            board=hashlib.sha256(raw["observation"].tobytes()).hexdigest()
            details=[]
            def observe(*args):
                res=data.ORIGINAL_PLANNER(*args)
                shortlist=None if res["ids"] is None else res["pairs"][res["ids"]].tolist()
                details.append(dict(shortlist=shortlist,selected=res["action"]))
                return res
            with patch.object(league,"plan",observe):
                move=choose(m,m.view,data.batch_obs(raw))
            assert len(details)==1 and list(move)==details[0]["selected"]
            decisions.append(dict(turn=m.battle.turn,board=board,**details[0]))
            done,reward=m.step(move)
            if done:break
        digest=hashlib.sha256(json.dumps(m.battle.input_log[2:],sort_keys=True,separators=(",",":")).encode()).hexdigest()
        if arm==TRAINED:
            original=data.read(ev.evalfile("searched",arm,r["index"],j))
            assert digest==original["digest"] and reward==original["reward"]
        else:
            assert reward==reference["reward"] and m.battle.turn==reference["turns"]
        traces[arm]=dict(reward=reward,digest=digest,decisions=decisions)
    league.write_locked(dest,dict(**r,rep=j,sim=reference["sim"],lineup=reference["lineup"],opp_lineup=reference["opp_lineup"],traces=traces))


def run(jobs):
    matched=ev.matches()
    tasks=[(r,j) for r in matched for j in (0,1)]
    with patch.object(study,"init",recovery.init):
        study.pool(trace,tasks,jobs)
    wins={a:0 for a in study.ARMS}
    changed={a:0 for a in study.ARMS}
    totals=dict(matched_requests=0,searched=0,shortlist_set_changed=0,shortlist_order_changed=0,fallback_changed=0,chosen_changed=0,mode_changed=0)
    example=None
    records=[]
    for r,j in tasks:
        row=data.read(study.RUN/"search-traces"/f"{r['index']}-{j}.json")
        b,c=[row["traces"][arm] for arm in ("incumbent",TRAINED)]
        exact={}
        for a in study.ARMS:
            game=data.read(ev.evalfile("searched",a,r["index"],j))
            wins[a]+=int(game["reward"]!=b["reward"])
            changed[a]+=int(game["digest"]!=b["digest"])
            exact[a]=dict(outcome_changed=game["reward"]!=b["reward"],transcript_changed=game["digest"]!=b["digest"])
        counts=dict.fromkeys(totals,0)
        for t,(x,y) in enumerate(zip(b["decisions"],c["decisions"])):
            # Compare only the common trajectory through its first differing decision.
            if x["board"]!=y["board"]:
                break
            counts["matched_requests"]+=1
            xs,ys=x["shortlist"],y["shortlist"]
            if xs is None or ys is None:
                counts["mode_changed"]+=int((xs is None)!=(ys is None))
                counts["fallback_changed"]+=int(xs is None and ys is None and x["selected"]!=y["selected"])
            else:
                counts["searched"]+=1
                counts["shortlist_set_changed"]+=int(set(map(tuple,xs))!=set(map(tuple,ys)))
                counts["shortlist_order_changed"]+=int(xs!=ys)
            if x["selected"]!=y["selected"]:
                counts["chosen_changed"]+=1
                if example is None:
                    example=dict(index=r["index"],rep=j,seed=r["seed"],turn=x["turn"],op=r["op"],own=r["own"],foe=r["foe"],before=x,after=y)
                break
        for k in totals:totals[k]+=counts[k]
        records.append({k:v for k,v in row.items() if k!="traces"}|dict(exact=exact,counts=counts))
    result=dict(games=len(tasks),comparison=totals,outcomes_changed=wins,transcripts_changed=changed,first_example=example,fixtures=records)
    league.write_locked(study.OUT/"search-traces.json",result)
    lines=["# Where did PPO change actual games?", "",
           f"We replayed the incumbent and the paired-return policy from native preview in all {len(tasks)} validation games. The paired-return transcripts matched the evaluation digests. The incumbent reproduced the archived outcome, turn count and both fours in every game.", "",
           "| Policy | Full game transcripts changed | Terminal outcomes changed |","|---|---:|---:|"]
    for a,title in zip(study.ARMS,("Equal-budget terminal PPO","PPO with paired returns","Short terminal PPO"),strict=True):
        lines.append(f"| {title} | {changed[a]} | {wins[a]} |")
    lines+=["",f"On the common trajectory through the first differing command, the incumbent and paired-return actor shared {totals['matched_requests']} decision requests. Both searched on {totals['searched']}. The set of shortlisted moves changed on {totals['shortlist_set_changed']} of those searches, and its ordered list changed on {totals['shortlist_order_changed']}. The executed joint command first diverged in {totals['chosen_changed']} games. The count includes {totals['fallback_changed']} divergences where both policies used their fallback.",
            "", "[Exact teams, lineups, seeds and comparison counts](search-traces.json) · [Full-game results](README.md) · [Changes in partner credit](partner-credit.md)"]
    (study.OUT/"search-traces.md").write_text("\n".join(lines)+"\n")
    print(result["comparison"],wins,changed,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--jobs",type=int,default=22)
    args=parser.parse_args()
    data.init()
    run(args.jobs)

