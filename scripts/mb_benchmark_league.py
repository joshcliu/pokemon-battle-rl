"""Champions M-B frozen opponent league. Run using the v1 Sketch5 environment."""
import argparse
import copy
import functools
import json
import multiprocessing
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import mb_benchmark_v1 as v1
import mb_neural_continuations as search
from eval_mb_long_ppo import FINAL, path_for
from mb_continuation_ablation import Hybrid
from mb_expert_iteration import leaf_value, plan, policy, prior_scores, public_info
from mb_mechanics_es import fitted
from mb_opening_planner import text_choice
from pokemon_rl.vgcbench import ZIP
from vgc_posttrain import Match, ROOT, batch_obs

NAME = "sketch5-mb-benchmark-league"
RUN = ROOT / "runs" / NAME
OUT = ROOT / "results" / NAME
OLD = ("champion-heuristic", "champion-bc-reply")
OPPONENTS = (*v1.OPPONENTS, *OLD)
PANELS = {"calibration": (0,), "screen": (1,), "full": (1,5,9)}
SEEDS = (2,3,4,5)
CHAMPION_SEED = 2

def write_locked(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(value, indent=2, sort_keys=True) + "\n"
    tmp = path.with_suffix(f".{os.getpid()}.new")
    tmp.write_text(body)
    try:
        try:
            os.link(tmp,path)
        except FileExistsError:
            if path.read_text()!=body:
                raise ValueError(f"Frozen file differs: {path}")
    finally:
        tmp.unlink()

@functools.lru_cache()
def backend(kind, role):
    search.RUN = RUN
    service = Hybrid() if kind=="bc-reply" else search.Continuations()
    service.mode = "opponent" if kind=="bc-reply" else "heuristic"
    service.audit = False
    service.counts = {"p1":0,"p2":0}
    return service

@functools.lru_cache()
def load_actor(seed, checkpoint):
    if not checkpoint:
        return policy(seed,2)
    state = torch.load(checkpoint,map_location="cpu",weights_only=True)
    model = copy.deepcopy(policy(seed,2))
    if "seed" in state and state["seed"] != seed:
        raise ValueError("Checkpoint seed mismatch")
    model.load_state_dict(state.get("model",state),strict=True)
    return model.eval().requires_grad_(False)

def observe(match, view):
    from poke_env.environment import DoublesEnv
    import numpy as np
    return batch_obs(dict(observation=match.player.embed_battle(view,fake_rating=2000),
                          action_mask=np.asarray(DoublesEnv.get_action_mask(view),dtype=np.int8)))

def battle_policy(kind, seed, own, foe, role, checkpoint=None):
    model = load_actor(seed, checkpoint)
    if kind=="actor":
        def greedy(match,view,obs):
            pairs,scores = prior_scores(model,obs,view,seed)
            return pairs[int(scores.argmax())].tolist()
        return greedy
    _, prior = public_info(own,foe,seed)
    beta = leaf_value(seed,2)
    service = backend(kind,role)
    def search_action(match,view,obs):
        side = view.player_role
        service.match = SimpleNamespace(view=view,battle=match.battle,side=side,foe=("p2" if side=="p1" else "p1"))
        service.model,service.seed = model,seed
        with patch.object(search.ei,"engine",lambda:service):
            return plan(model,obs,view,seed,prior,beta)["action"]
    return search_action

def league_opponent(match, opponent, own, foe):
    if opponent not in OLD:
        v1.set_opponent(match,opponent)
        return
    kind = "heuristic" if opponent==OLD[0] else "bc-reply"
    rival = battle_policy(kind,CHAMPION_SEED,foe,own,"opponent")
    match.opponent = copy.copy(match.opponent)
    match.opponent.generator = torch.Generator()
    def order(view):
        action = rival(match,view,observe(match,view))
        return text_choice(view,action).removeprefix("/choose ")
    match.opponent.order = order

def spec_lock():
    spec = json.loads((v1.OUT/"development.json").read_text())
    assert spec==json.loads(json.dumps(v1.manifest()))
    inputs = [v1.OUT/"development.json",v1.OUT/"rosters.json",Path(__file__),
              OUT/"protocol.md",ZIP,path_for("shared",2,FINAL)]
    for name in ("mb_benchmark_v1","mb_expert_iteration","mb_neural_continuations","mb_continuation_ablation","mb_opponent_belief","mb_mechanics_es"):
        inputs.append(ROOT/"scripts"/(name+".py"))
    for name in ("public_reply_search","neural_continuations","factorial_continuations"):
        inputs.append(ROOT/"simulator"/(name+".cjs"))
    for s in SEEDS:
        inputs.extend(ROOT/f"runs/sketch5-mb-expert-iteration/round-2/{f}-{s}.{ext}" for f,ext in (("policy","pt"),("value","npy")))
    return dict(opponents=OPPONENTS,champion_seed=CHAMPION_SEED,panels=PANELS,team_a=spec["a"],team_b=spec["b"],
                inputs={str(p.relative_to(ROOT)):v1.filehash(p) for p in inputs},
                mechanics={s:fitted(s).tolist() for s in SEEDS})

@torch.no_grad()
def play(task):
    mode,label,seed,shift,i,d,op,own,foe,checkpoint=task
    dest=RUN/"games"/label/f"{seed}-{shift}-{i}-{d}-{op}.json"
    if dest.exists():return
    offset=v1.SHIFTS.index(shift)
    sim=1_047_000_000+(seed-2)*100_000+offset*2000+i*10+d
    seat=("p1","p2")[(seed+i+d+offset)%2]
    act=battle_policy(mode,seed,own,foe,"candidate",checkpoint)
    match=Match()
    league_opponent(match,op,own,foe)
    match.reset(own,foe,sim,seat,preview="native")
    torch.manual_seed(sim+700_000_000)
    times=[]
    while True:
        start=time.perf_counter()
        action=act(match,match.view,batch_obs(match.obs()))
        times.append(time.perf_counter()-start)
        done,reward=match.step(action)
        if done:break
    row=dict(candidate=label,seed=seed,shift=shift,pair=i,direction=d,opponent=op,sim=sim,seat=seat,own=Path(own).stem,
             foe=Path(foe).stem,lineup=match.lineup,opp_lineup=match.opponent.lineup,reward=reward,turns=match.battle.turn,
             decisions=len(times),seconds=times)
    v1.save(dest,row)

def prepare(args):
    if args.mode not in ("actor","heuristic","bc-reply"):
        raise ValueError("Unknown candidate mode")
    if args.checkpoint and not args.label:
        raise ValueError("Give the trained candidate a version label")
    label=args.label or "round2-"+args.mode
    if not re.fullmatch(r"[a-zA-Z0-9_-]+",label):
        raise ValueError("Invalid candidate label")
    spec=spec_lock()
    write_locked(OUT/"protocol.json",spec)
    weights=OUT/"weights.json"
    if args.panel!="calibration" and not weights.exists():
        raise ValueError("Calibrate and lock the mixture before scoring")
    RUN.mkdir(parents=True,exist_ok=True)
    files={s:str(Path(args.checkpoint.format(seed=s)).resolve()) if args.checkpoint else None for s in args.seeds}
    for s,ck in files.items():
        version=dict(mode=args.mode,seed=s,protocol=v1.filehash(OUT/"protocol.json"),
                     policy_sha256=v1.filehash(Path(ck)) if ck else v1.filehash(ROOT/f"runs/sketch5-mb-expert-iteration/round-2/policy-{s}.pt"))
        write_locked(RUN/"versions"/label/f"{s}.json",version)
    tasks=[]
    for s in sorted(set(args.seeds)):
        for shift in PANELS[args.panel]:
            for i,a in enumerate(spec["team_a"]):
                b=spec["team_b"][(i+shift)%16]
                for d,(own,foe) in enumerate(((a,b),(b,a))):
                    for op in OPPONENTS:
                        tasks.append((args.mode,label,s,shift,i,d,op,own,foe,files[s]))
    return label,tasks

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode",choices=("actor","heuristic","bc-reply"),default="heuristic")
    ap.add_argument("--label")
    ap.add_argument("--checkpoint",help="Round-2-compatible model state or bundle; {seed} expands per checkpoint")
    ap.add_argument("--panel",choices=PANELS,default="screen")
    ap.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=[2])
    ap.add_argument("--jobs",type=int,default=20)
    args=ap.parse_args()
    label,tasks=prepare(args)
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn")) as pool:
        list(pool.map(play,tasks))
    from report_mb_benchmark_league import score
    score(label,args.panel,sorted(set(args.seeds)))

if __name__=="__main__":
    main()
