"""Terminal comparisons of two legal commands from matched training-roster positions."""
import argparse
import functools
import gzip
import multiprocessing
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

import mb_benchmark_league as league
import mb_expert_iteration as ei
from mb_pair_policy import SEEDS, TEMPERATURE, move_table, semantics
from mb_rollout_branches import pairing, restore_root
from train_mb_pair_ppo import init, train_roster
from vgc_posttrain import Match, batch_obs

NAME = "sketch5-mb-pair-outcomes"
RUN = league.ROOT / "runs" / NAME
OUT = league.ROOT / "results" / NAME
TRAIN = 480
TOTAL = 600
DRAWS = 4
TACTICS = {"protect", "detect", "followme", "ragepowder", "wideguard", "tailwind",
           "helpinghand", "trickroom", "fakeout", "switcheroo", "allyswitch"}

def file(index):
    return RUN / "branches" / f"{index:04d}.pkl.gz"

def alternative(pairs, scores, semantic, index):
    order = scores.argsort()[::-1]
    first = pairs[order[0]]
    tactical = {move_table()[m] for m in TACTICS if m in move_table()}
    candidates = []
    for rank, j in enumerate(order[1:32], 2):
        changed = np.flatnonzero(first != pairs[j])
        if len(changed) != 1:
            continue
        slot = int(changed[0])
        a, b = first[slot], pairs[j, slot]
        if a >= 7 and b >= 7 and (a - 7)//5 == (b - 7)//5:
            kind = "target"
        elif min(a, b) in range(1, 7) or tactical.intersection((semantic[slot,a], semantic[slot,b])):
            kind = "tactical"
        else:
            kind = "move"
        candidates.append((int(j), rank, slot, kind))
    if not candidates:
        return None
    # Vary tactical type, controlled slot and whether the foil is already near the front.
    kind = ("target", "tactical", "move")[(index//2)%3]
    candidates.sort(key=lambda v: (v[3]!=kind, v[2]!=(index%2), (v[1]>8)!=bool((index//6)%2), v[1]))
    j, rank, slot, kind = candidates[0]
    return [int(order[0]),j], rank, slot, kind

@torch.no_grad()
def collect(index):
    path = file(index)
    if path.exists():
        return
    seed = SEEDS[index % len(SEEDS)]
    opponent = league.OPPONENTS[(index//4)%5]
    own, foe, seat = pairing(seed, 230000+index)
    if (index//20)%2:
        own, foe = foe, own
    setup = (train_roster(own), train_roster(foe), 1546000000+index, seat)
    sim = setup[2]
    match = Match()
    model = ei.policy(seed, 2)
    league.league_opponent(match, opponent, own, foe)
    match.reset(*setup, preview="native")
    history = []
    row = dict(index=index, seed=seed, opponent=opponent, own=Path(own).stem, foe=Path(foe).stem,
               sim=sim, seat=seat, lineup=match.lineup, opp_lineup=match.opponent.lineup)
    for depth in range(9):
        raw = match.obs()
        pairs, lp = ei.distribution(model, batch_obs(raw))
        phi = ei.mechanics(match.view,pairs)
        bias = phi @ ei.fitted(seed)
        scores = lp.numpy()+bias
        if depth >= (index//7)%5 and len(pairs)>8 and not any(match.view.force_switch):
            sem = semantics(match.view, pairs)
            candidate = alternative(pairs.numpy(), scores, sem, index)
            if candidate:
                choices, rank, slot, kind = candidate
                row.update(raw=raw, pairs=pairs.numpy(), biases={s:(phi@ei.fitted(s)).astype(np.float32) for s in SEEDS},
                           power=phi[:,0], semantic=sem, choices=choices, rank=rank, slot=slot, kind=kind,
                           turn=match.battle.turn, prefix=history.copy())
                break
        action=pairs[int(scores.argmax())].tolist()
        done,_=match.step(action)
        history.append(action)
        if done:
            break
    if "choices" in row:
        outcomes=[]
        for j in row["choices"]:
            reps=[]
            for draw in range(DRAWS):
                restore_root(match,setup,history,row["raw"])
                rng=torch.Generator().manual_seed(sim+13000+draw*97000)
                match.opponent.generator.manual_seed(sim+43000+draw*97000)
                done,r=match.step(row["pairs"][j].tolist())
                while not done:
                    ps,sc=ei.prior_scores(model,batch_obs(match.obs()),match.view,seed)
                    k=torch.multinomial(torch.from_numpy(sc/TEMPERATURE).softmax(0),1,generator=rng).item()
                    done,r=match.step(ps[k].tolist())
                reps.append(r)
            outcomes.append(reps)
        row["outcomes"]=outcomes
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(f".{os.getpid()}.tmp")
    with gzip.open(tmp,"wb",compresslevel=1) as stream:
        pickle.dump(row,stream,protocol=5)
    tmp.replace(path)

def read(index):
    with gzip.open(file(index),"rb") as stream:
        return pickle.load(stream)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--jobs",type=int,default=40)
    args=ap.parse_args()
    init()
    league.write_locked(OUT/"branch-inputs.json",dict(protocol=league.v1.filehash(OUT/"protocol.md"),
                        generator=league.v1.filehash(Path(__file__)),train=TRAIN,total=TOTAL,draws=DRAWS))
    with ProcessPoolExecutor(args.jobs, mp_context=multiprocessing.get_context("spawn"), initializer=init) as pool:
        for k,_ in enumerate(pool.map(collect,range(TOTAL)),1):
            if k%40==0:print(k,"/",TOTAL,flush=True)

