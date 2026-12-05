"""M-B development benchmark. Run on Sketch5 with the gap-study environment."""
import argparse
import copy
import functools
import gzip
import hashlib
import importlib
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import mb_neural_continuations as search
import mb_continuation_ablation as ablation
from mb_expert_iteration import leaf_value, plan, policy, prior_scores, public_info, transfer_rival
from mb_opening_planner import text_choice
from poke_env.environment import DoublesEnv
from vgc_posttrain import Match, ROOT, batch_obs

OUT=ROOT/"results/sketch5-mb-benchmark-v1"
RUN=ROOT/"runs/sketch5-mb-benchmark-v1"
OPPONENTS=("released-bc","independent-ppo","round2-reference")
SHIFTS=(0,1,5,9)
BUILTINS=("round2-actor","round2-search","bc-reply-search")

def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj,indent=2)+"\n")
    tmp.replace(path)

def filehash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def manifest():
    specs=[json.loads((ROOT/f"results/sketch5-mb-{name}/rosters.json").read_text())
           for name in ("gap-ppo","neural-continuations")]
    reserved=json.loads((OUT/"rosters.json").read_text())
    a=specs[0]["test_a"]+specs[1]["test_a"]
    b=specs[0]["test_b"]+specs[1]["test_b"]
    assert len(set(a+b))==32 and not set(a+b).intersection(reserved["test_a"]+reserved["test_b"])
    for spec in specs:
        assert all(filehash(ROOT/p)==h for p,h in spec["sha256"].items())
    return dict(format=reserved["format"],a=a,b=b,shifts=SHIFTS,opponents=OPPONENTS,
                team_sha256={p:filehash(ROOT/p) for p in a+b},
                teams_by_pair=[[Path(a[i]).stem,Path(b[(i+shift)%16]).stem] for shift in SHIFTS for i in range(16)],
                reserved_sha256=filehash(OUT/"rosters.json"))

def set_opponent(match,op):
    if op=="independent-ppo":
        transfer_rival(match)
    elif op=="round2-reference":
        other=policy(3,2)
        match.opponent=copy.copy(match.opponent)
        match.opponent.generator=torch.Generator()
        def order(view):
            obs=dict(observation=match.player.embed_battle(view,fake_rating=2000),
                     action_mask=np.asarray(DoublesEnv.get_action_mask(view),dtype=np.int8))
            pairs,scores=prior_scores(other,batch_obs(obs),view,3)
            return text_choice(view,pairs[int(scores.argmax())].tolist()).removeprefix("/choose ")
        match.opponent.order=order

@functools.lru_cache()
def frozen_search():
    search.RUN=RUN
    obj=search.Continuations()
    obj.mode="heuristic"
    return obj

@functools.lru_cache()
def custom_factory(name,seed):
    module,factory=name.split(":")
    return getattr(importlib.import_module(module),factory)(seed)

@torch.no_grad()
def play(task):
    candidate,label,s,k,i,d,op,own,foe,record=task
    dest=RUN/"games"/label/f"{s}-{k}-{i}-{d}-{op}.json"
    replay=OUT/"replays"/label/f"{s}-{SHIFTS[k]}-{i}-{d}-{op}.json.gz"
    if dest.exists() and (not record or replay.exists()):return
    sim=1_047_000_000+(s-2)*100_000+k*2000+i*10+d
    seat=("p1","p2")[(s+i+d+k)%2]
    if candidate in ("round2-search","bc-reply-search"):
        _,prior=public_info(own,foe,s)
        beta=leaf_value(s,2)
    match=Match()
    set_opponent(match,op)
    match.reset(own,foe,sim,seat,preview="native")
    torch.manual_seed(sim+700_000_000)
    turns=0
    if candidate in BUILTINS:
        model=policy(s,2)
    else:
        custom=custom_factory(candidate,s)
    if candidate=="bc-reply-search":
        forecaster=ablation.configure("opponent",match,model,s)
    times=[]; decisions=[]
    while True:
        start=time.perf_counter()
        obs=batch_obs(match.obs())
        if candidate=="bc-reply-search":
            with patch.object(search.ei,"engine",lambda:forecaster):
                action=plan(model,obs,match.view,s,prior,beta)["action"]
        elif candidate=="round2-search":
            with patch.object(search.ei,"engine",frozen_search):
                action=plan(model,obs,match.view,s,prior,beta)["action"]
        elif candidate=="round2-actor":
            pairs,scores=prior_scores(model,obs,match.view,s)
            action=pairs[int(scores.argmax())].tolist()
        else:
            action=custom(match.view,obs)
        times.append(time.perf_counter()-start)
        if record:
            decisions.append(dict(turn=match.view.turn,order=text_choice(match.view,action),action=[int(x) for x in action]))
        done,reward=match.step(action)
        turns+=1
        if done:break
    row=dict(candidate=label,seed=s,shift=SHIFTS[k],pair=i,direction=d,opponent=op,sim=sim,seat=seat,
                   own=Path(own).stem,foe=Path(foe).stem,lineup=match.lineup,opp_lineup=match.opponent.lineup,
                   reward=reward,turns=match.battle.turn,decisions=turns,seconds=times)
    if dest.exists():
        previous=json.loads(dest.read_text())
        assert all(previous[k]==v for k,v in row.items() if k!="seconds")
    else:save(dest,row)
    if record:
        replay.parent.mkdir(parents=True,exist_ok=True)
        tmp=replay.with_suffix(f".{os.getpid()}.tmp")
        with gzip.open(tmp,"wt") as f:
            json.dump(dict(game=row,learner_decisions=decisions,public_log=[x for x in match.battle.log if not x.startswith("|t:|")]),f)
        tmp.replace(replay)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--candidate",default="round2-actor",help="round2-actor, round2-search, bc-reply-search, or module:factory(seed) returning act(view, batched_obs)")
    ap.add_argument("--label",help="Unique immutable version label for an external candidate")
    ap.add_argument("--candidate-file",type=Path,help="Versioned checkpoint or manifest for external candidate")
    ap.add_argument("--seeds",type=int,nargs="+",default=[2],choices=range(2,6))
    ap.add_argument("--full",action="store_true")
    ap.add_argument("--jobs",type=int,default=16)
    ap.add_argument("--replay",nargs=5,metavar=("SEED","OFFSET","PAIR","DIRECTION","OPPONENT"))
    args=ap.parse_args()
    import re
    custom=args.candidate not in BUILTINS
    if custom and (":" not in args.candidate or not args.candidate_file or not args.label):
        ap.error("External candidates need module:factory, --label, and --candidate-file.")
    label=args.label or args.candidate
    if not re.fullmatch(r"[a-zA-Z0-9_-]+",label):ap.error("Use a filename-safe candidate label.")
    RUN.mkdir(parents=True,exist_ok=True)
    spec=manifest()
    frozen=OUT/"development.json"
    if frozen.exists():assert json.loads(frozen.read_text())==json.loads(json.dumps(spec))
    else:save(frozen,spec)
    sources={f"round2-{s}":filehash(ROOT/f"runs/sketch5-mb-expert-iteration/round-2/policy-{s}.pt") for s in (2,3,4,5)}
    if custom:
        module=importlib.import_module(args.candidate.split(":")[0])
        sources={"candidate_file":filehash(args.candidate_file),"adapter":filehash(Path(module.__file__))}
    version=dict(candidate=args.candidate,sources=sources,development=filehash(frozen))
    version_file=RUN/"games"/label/"version.json"
    if version_file.exists():assert json.loads(version_file.read_text())==version
    else:save(version_file,version)
    if args.replay:
        rs,shift,pi,di=map(int,args.replay[:4])
        op=args.replay[4]
        if rs not in (2,3,4,5) or shift not in SHIFTS or not 0<=pi<16 or di not in (0,1) or op not in OPPONENTS:
            ap.error("Invalid replay fixture.")
        a,b=spec["a"][pi],spec["b"][(pi+shift)%16]
        own,foe=(b,a) if di else (a,b)
        play((args.candidate,label,rs,SHIFTS.index(shift),pi,di,op,own,foe,True))
        return
    tasks=[]
    for s in sorted(set(args.seeds)):
        for k,shift in enumerate(SHIFTS if args.full else (0,)):
            for i,a in enumerate(spec["a"]):
                b=spec["b"][(i+shift)%16]
                for d,(own,foe) in enumerate(((a,b),(b,a))):
                    for op in OPPONENTS:tasks.append((args.candidate,label,s,k,i,d,op,own,foe,False))
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn")) as pool:
        list(pool.map(play,tasks))
    rows=[json.loads((RUN/"games"/label/f"{s}-{k}-{i}-{d}-{op}.json").read_text())
          for _,_,s,k,i,d,op,_,_,_ in tasks]
    assert len(rows)==len({(r["seed"],r["shift"],r["pair"],r["direction"],r["opponent"]) for r in rows})
    scores={}
    for op in OPPONENTS:
        group=[r for r in rows if r["opponent"]==op]
        scores[op]=dict(wins=sum(r["reward"]==1 for r in group),draws=sum(r["reward"]==0 for r in group),
                        games=len(group),score=float(np.mean([(r["reward"]+1)/2 for r in group])))
    summary=dict(candidate=label,split="development",panel="full" if args.full else "screen",
                 seeds=sorted(set(args.seeds)),opponents=scores,macro=float(np.mean([v["score"] for v in scores.values()])),
                 median_decision_s=float(np.median([t for r in rows for t in r["seconds"]])),games=len(rows))
    slug=label+"-"+summary["panel"]+"-"+"-".join(map(str,summary["seeds"]))
    save(OUT/"scores"/(slug+".json"),summary)
    (OUT/"scores"/(slug+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in rows))
    print(json.dumps(summary,indent=2))

if __name__=="__main__":main()
