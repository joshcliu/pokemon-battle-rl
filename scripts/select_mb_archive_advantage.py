"""Choose the action-value residual scale on disjoint training fixtures with deployed search."""
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np
import mb_archive_advantage as fitted
import mb_benchmark_league as league
import mb_deployed_policy_search as deployed
from train_mb_pair_ppo import init

SCALES=(0.,3.,10.,30.)

def path(stage,k,i):
    return fitted.RUN/"validation"/f"{stage}-{k}-{i}.json"

def play(task):
    stage,k,i=task
    with patch.object(deployed,"game_path",path),patch.object(deployed,"policy",fitted.policy):
        deployed.play((stage,k,i,SCALES[k]))

def main():
    init()
    mix=json.loads((league.OUT/"weights.json").read_text())["weights"]
    stages=(37,38)
    tasks=[(stage,k,i) for stage in stages for i in range(deployed.GAMES) for k in range(len(SCALES))]
    with ProcessPoolExecutor(20,mp_context=multiprocessing.get_context("spawn"),initializer=init) as pool:
        list(pool.map(play,tasks))
    with patch.object(deployed,"game_path",path):
        scores=[np.mean([deployed.fitness(stage,k,mix) for stage in stages]) for k in range(len(SCALES))]
    winner=1+int(np.argmax(scores[1:]))
    league.write_locked(fitted.OUT/"scale.json",dict(scales=SCALES,validation=scores,scale=SCALES[winner],
            games_per_scale=len(stages)*deployed.GAMES,stages=stages,reference=SCALES[0]))
    print(scores,"challenger scale",SCALES[winner],flush=True)

if __name__=="__main__":main()

