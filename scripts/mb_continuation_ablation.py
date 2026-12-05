"""Frozen full-game factorial and matched replay diagnostics on Sketch5."""
import argparse
import atexit
import functools
import hashlib
import json
import multiprocessing
import selectors
import subprocess
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import torch
import mb_neural_continuations as base
from mb_opening_planner import text_choice
from vgc_posttrain import Match, batch_obs

ROOT = base.ROOT
PARENT = base.OUT
OUT = ROOT/"results/sketch5-mb-continuation-ablation"
RUN = ROOT/"runs/sketch5-mb-continuation-ablation"
MODES = ("heuristic", "own", "opponent", "neural")
LEARNED = {"heuristic": [], "own":["p1"], "opponent":["p2"], "neural":["p1","p2"], "audit":[]}

def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, separators=(",",":")))
    tmp.replace(path)

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",",":")).encode()).hexdigest()

@functools.lru_cache()
def references():
    refs = {}
    for line in (PARENT/"games.jsonl").read_text().splitlines():
        r = json.loads(line)
        refs[r["seed"],r["pair"],r["direction"],r["mode"]] = r
    return refs

@functools.lru_cache()
def cases():
    refs = references()
    ids = [(s,i,d) for s,i,d,m in refs if m=="heuristic" and refs[s,i,d,m]["reward"]!=refs[s,i,d,"neural"]["reward"]]
    assert len(ids)==12
    return sorted(ids)

class Hybrid(base.Continuations):
    def __init__(self):
        self.proc = subprocess.Popen([base.node_binary(), str(ROOT/"simulator/factorial_continuations.cjs"),
                 str(base.CACHE/"showdown"), str(base.helper())], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                 text=True, bufsize=1)
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.proc.stdout, selectors.EVENT_READ)
        atexit.register(self.close)

    def call(self, data):
        if "orders" in data:
            data = dict(data, learned=LEARNED[self.mode])
        return super().call(data)

@functools.lru_cache()
def engine(hybrid):
    base.RUN = RUN
    return Hybrid() if hybrid else base.Continuations()

def setup(seed, i, d):
    ref=references()[seed,i,d,"heuristic"]
    spec=json.loads((PARENT/"rosters.json").read_text())
    a,b=spec["test_a"][i],spec["test_b"][i]
    own,foe=(b,a) if d else (a,b)
    _,prior=base.ei.public_info(own,foe,seed)
    model,beta=base.ei.policy(seed,2),base.ei.leaf_value(seed,2)
    match=Match()
    match.reset(own,foe,ref["sim"],ref["side"],preview="native")
    torch.manual_seed(ref["sim"]+700_000_000)
    assert (match.lineup,match.opponent.lineup)==(ref["lineup"],ref["opp_lineup"])
    return ref,match,model,prior,beta

def configure(mode,match,model,seed):
    e=engine(mode in ("own","opponent","audit"))
    e.mode,e.match,e.model,e.seed=mode,match,model,seed
    e.audit,e.audited,e.counts=False,0,{"p1":0,"p2":0}
    return base.OpeningAudit(e)

def choose(f,model,match,seed,prior,beta):
    with patch.object(base.ei,"engine",lambda:f):
        return base.ei.plan(model,batch_obs(match.obs()),match.view,seed,prior,beta)

def public_events(log):
    return [line for line in log if not line.startswith("|t:|")]

def log_state(match):
    def show(m):
        return None if m is None else [m.name,round(m.current_hp_fraction,3)]
    return dict(turn=match.view.turn,own=[show(m) for m in match.view.active_pokemon],
                foe=[show(m) for m in match.view.opponent_active_pokemon],
                board=digest(public_events(match.battle.log)))

def plan_summary(match,res):
    choices=[]
    for j,idx in enumerate(res["ids"] or []):
        act=res["pairs"][idx].tolist()
        choices.append(dict(action=act,order=text_choice(match.view,act).removeprefix("/choose "),
                       value=float(res["values"][j]),score=float(res["values"][j]+res["gap"][j])))
    return dict(action=res["action"],order=text_choice(match.view,res["action"]).removeprefix("/choose "),
                candidates=choices,worlds=res["worlds"])

def filename(s,i,d,mode):
    return RUN/"games"/f"{s}-{i}-{d}-{mode}.json"

@torch.no_grad()
def play(s,i,d,mode):
    dest=filename(s,i,d,mode)
    if dest.exists():return
    ref,match,model,prior,beta=setup(s,i,d)
    f=configure(mode,match,model,s)
    trace=[]; searched=[]; seconds=[]
    tracing=(s,i,d) in cases()
    done=False
    while not done:
        start=time.perf_counter()
        res=choose(f,model,match,s,prior,beta)
        seconds.append(time.perf_counter()-start)
        searched.append(res["worlds"])
        before=len(match.battle.log)
        if tracing:
            row=dict(**log_state(match),**plan_summary(match,res))
        done,reward=match.step(res["action"])
        if tracing:
            row["events"]=public_events(match.battle.log[before:])
            trace.append(row)
    assert f.opening==ref["opening_audit"]
    row={k:ref[k] for k in ("seed","pair","direction","side","sim","own","foe","lineup","opp_lineup")}
    row.update(mode=mode,reward=reward,turns=match.battle.turn,worlds=searched,seconds=seconds,
               first=trace[0]["action"] if tracing else None,opening_audit=f.opening,learned_commands=f.engine.counts)
    if mode in ("neural","heuristic"):
        old=references()[s,i,d,mode]
        assert all(row[k]==old[k] for k in ("reward","turns","first","worlds","opening_audit"))
    if mode in ("own","opponent"):
        assert all((n>0)==(side in LEARNED[mode]) for side,n in f.engine.counts.items())
    if tracing: row["decisions"]=trace
    dump(dest,row)

@torch.no_grad()
def diagnose(s,i,d):
    dest=RUN/"cases"/f"{s}-{i}-{d}.json"
    if dest.exists():return
    h,n=[json.loads(filename(s,i,d,m).read_text()) for m in ("heuristic","neural")]
    a,b=h["decisions"],n["decisions"]
    j=next(idx for idx,(x,y) in enumerate(zip(a,b)) if x["action"]!=y["action"])
    for k in range(j+1):
        assert a[k]["board"]==b[k]["board"]
        if k<j:assert a[k]["events"]==b[k]["events"]
    ref,match,model,prior,beta=setup(s,i,d)
    for prev in a[:j]:
        assert not match.step(prev["action"])[0]
    assert log_state(match)["board"]==a[j]["board"]
    choices={}
    audits=[]
    for m in MODES:
        f=configure(m,match,model,s)
        r=choose(f,model,match,s,prior,beta)
        choices[m]=plan_summary(match,r)
        audits.append(f.opening)
    assert audits[0] and all(x==audits[0] for x in audits)
    assert choices["neural"]["action"]==b[j]["action"] and choices["heuristic"]["action"]==a[j]["action"]
    # Change only the first disagreed command, then hand every subsequent choice back to the heuristic planner.
    done,reward=match.step(b[j]["action"])
    f=configure("heuristic",match,model,s)
    while not done:
        r=choose(f,model,match,s,prior,beta)
        done,reward=match.step(r["action"])
    dump(dest,dict(seed=s,pair=i,direction=d,sim=ref["sim"],own=ref["own"],foe=ref["foe"],side=ref["side"],
                   index=j,turn=a[j]["turn"],our_active=a[j]["own"],their_active=a[j]["foe"],choices=choices,
                   heuristic_events=a[j]["events"],neural_events=b[j]["events"],root_audit=audits[0],
                   heuristic_reward=h["reward"],neural_reward=n["reward"],single_change_reward=reward))

@torch.no_grad()
def audit():
    for s,i,d in [(2,0,0),(2,0,1)]:
        _,match,model,prior,beta=setup(s,i,d)
        orig=configure("heuristic",match,model,s)
        via=configure("audit",match,model,s)
        for _ in range(3):
            r=choose(orig,model,match,s,prior,beta)
            alt=choose(via,model,match,s,prior,beta)
            assert plan_summary(match,r)==plan_summary(match,alt)
            if match.step(r["action"])[0]:break

def job(task):
    kind,s,i,d,m=task
    try:
        if kind=="cases":diagnose(s,i,d)
        else:play(s,i,d,m)
        print("done",*task,flush=True)
        return True
    except Exception:
        (RUN/f"error-{kind}-{s}-{i}-{d}-{m}.txt").write_text(traceback.format_exc())
        print("failed",*task,flush=True)
        for h in (False,True):
            if engine.cache_info().currsize:engine(h).close()
        engine.cache_clear()
        return False

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("replays","hybrids","cases","audit"))
    ap.add_argument("--jobs",type=int,default=20)
    args=ap.parse_args()
    RUN.mkdir(parents=True,exist_ok=True)
    spec=json.loads((PARENT/"rosters.json").read_text())
    assert all(hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==h for path,h in spec["sha256"].items())
    if args.stage=="audit":audit();return
    ids=cases() if args.stage in ("replays","cases") else [(s,i,d) for s in (2,3,4,5) for i in range(8) for d in range(2)]
    modes={"replays":["heuristic","neural"],"cases":["all"],"hybrids":["own","opponent"]}[args.stage]
    tasks=[(args.stage,s,i,d,m) for s,i,d in ids for m in modes]
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn")) as pool:
        result=list(pool.map(job,tasks))
    if not all(result):raise RuntimeError(f"{len(result)-sum(result)} failed fixtures")

if __name__=="__main__":main()
