"""Play both PPO arms against the five frozen opponents at a matched milestone."""
import argparse
import functools
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import mb_benchmark_league as league
from compare_mb_benchmark_league import compare
from mb_pair_policy import ARMS, BLOCK, SEEDS, OUT, checkpoint, load, make_policy
from report_mb_benchmark_league import score
from train_mb_pair_ppo import init

original_policy = league.battle_policy

@functools.lru_cache(maxsize=4)
def actor(seed, arm, update):
    return load(seed, arm, update).requires_grad_(False)

def play(job):
    task, arm, update = job
    def build(mode, seed, own, foe, role, ck=None):
        if role == "candidate":
            return make_policy(actor(seed, arm, update), seed, own, foe, mode)
        return original_policy(mode, seed, own, foe, role, ck)
    with patch.object(league, "battle_policy", build):
        league.play(task)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", choices=(16384,65536), type=int, required=True)
    ap.add_argument("--jobs", type=int, default=48)
    args = ap.parse_args()
    init()
    update = args.steps // BLOCK
    jobs, labels = [], {}
    for arm in ARMS:
        for mode in ("actor", "heuristic"):
            key = (arm, mode)
            labels[key] = f"pairppo-{args.steps}-{arm}-{mode}"
            ck = str(checkpoint("{seed}", arm, update))
            _, tasks = league.prepare(SimpleNamespace(mode=mode, label=labels[key],
                checkpoint=ck, seeds=SEEDS, panel="screen"))
            jobs.extend((t,arm,update) for t in tasks)
    jobs.sort(key=lambda job: (-league.OPPONENTS.index(job[0][6]), job[0][4], job[0][1]))
    with ProcessPoolExecutor(args.jobs, mp_context=multiprocessing.get_context("spawn"), initializer=init) as pool:
        for i,_ in enumerate(pool.map(play, jobs),1):
            if i%128==0:print(i,"/",len(jobs),flush=True)
    scores, deltas = {}, {}
    seeds = list(SEEDS)
    for key,label in labels.items():
        scores[label] = score(label, "screen", seeds)
        parent = "round2-" + key[1]
        deltas[label] = compare(parent,label,"screen",seeds)
    contrasts = {mode:compare(labels["control",mode], labels["pair",mode],"screen",seeds)
                 for mode in ("actor","heuristic")}
    passed = [row["challenger"] for row in deltas.values()
              if row["weighted_delta"]>0 and sum(x>1e-12 for x in row["per_seed"].values())>=2]
    league.v1.save(OUT/f"screen-{args.steps}.json",dict(scores=scores,versus_parent=deltas,
                   pair_versus_control=contrasts,passed=passed))
    print("Screen gate:", passed, flush=True)

if __name__ == "__main__":main()

