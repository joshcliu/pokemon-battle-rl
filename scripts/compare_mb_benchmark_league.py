"""Compare any two frozen-league candidate labels on paired game outcomes."""
import argparse
import json
from collections import defaultdict

import numpy as np

from mb_benchmark_league import OPPONENTS, OUT, PANELS, SEEDS, v1
from report_mb_benchmark_league import interval, read_rows

def compare(baseline, challenger, panel, seeds):
    rows_a=read_rows(baseline,panel,seeds)
    rows_b=read_rows(challenger,panel,seeds)
    weights_file=OUT/"weights.json"
    setup=json.loads(weights_file.read_text())
    assert setup["protocol_sha256"]==v1.filehash(OUT/"protocol.json")
    weights=setup["weights"]
    assert np.isclose(sum(weights.values()),1)
    cells=defaultdict(float)
    per_op={op:[] for op in OPPONENTS}
    seed_scores=defaultdict(float)
    for a,b in zip(rows_a,rows_b,strict=True):
        assert all(a[k]==b[k] for k in ("seed","sim","shift","pair","direction","opponent","own","foe","seat","lineup","opp_lineup"))
        op=a["opponent"]
        delta=(b["reward"]-a["reward"])/2
        cells[a["shift"],a["pair"]]+=weights[op]*delta/(2*len(seeds))
        seed_scores[a["seed"]]+=weights[op]*delta/(32*len(PANELS[panel]))
        per_op[op].append(delta)
    result=dict(baseline=baseline,challenger=challenger,panel=panel,seeds=seeds,games=len(rows_a),
                weighted_delta=float(np.mean(list(cells.values()))),paired_95_ci=interval(cells),per_seed=seed_scores,
                per_opponent={op:dict(score_delta=float(np.mean(values)),improved=sum(x>0 for x in values),
                                       regressed=sum(x<0 for x in values),tied=sum(x==0 for x in values)) for op,values in per_op.items()},
                weights_sha256=v1.filehash(weights_file))
    dest=OUT/"comparisons"/(baseline+"--"+challenger+"-"+panel+"-"+"-".join(map(str,seeds))+".json")
    v1.save(dest,result)
    return result

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("baseline"); ap.add_argument("challenger")
    ap.add_argument("--panel",choices=PANELS,default="screen")
    ap.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=[2])
    args=ap.parse_args()
    print(json.dumps(compare(args.baseline,args.challenger,args.panel,sorted(set(args.seeds))),indent=2))
