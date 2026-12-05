"""Audit how action preferences change during joint training on fixed positions."""
from unittest.mock import patch

import eval_mb_pair_outcomes as evaluation
import mb_benchmark_league as league
from mb_pair_outcome_data import OUT,TOTAL,TRAIN,read
from mb_pair_policy import BLOCK
from train_mb_pair_ppo import init

def main():
    init()
    splits={"training":[read(i) for i in range(TRAIN)],"fresh":[read(i) for i in range(TRAIN,TOTAL)]}
    results={}
    for update in (1,4,8):
        with patch.object(evaluation,"UPDATES",update):
            evaluation.diagnostic_actor.cache_clear()
            row={}
            for split,bank in splits.items():
                stats=evaluation.diagnostic(bank)
                row[split]={k:stats[k] for k in ("eligible","strict","alternative_better")}
                row[split]["models"]={arm:stats["summary"][arm] for arm in ("rate","paired")}
            results[str(update*BLOCK)]=row
    league.v1.save(OUT/"learning.json",results)

if __name__=="__main__":main()

