"""Build cost-matched action rectangles exclusively on the prior training split."""
import functools
import gzip
import multiprocessing
import pickle
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import mb_benchmark_league as league
import mb_pair_outcome_data as source
import probe_mb_pair_interactions as probe
from train_mb_pair_ppo import init

NAME="sketch5-mb-rectangle-ppo"
RUN=league.ROOT/"runs"/NAME
OUT=league.ROOT/"results"/NAME

def path(i):
    return RUN/"rectangles"/f"{i}.pkl.gz"

def collect(i):
    assert 0 <= i < source.TRAIN
    with patch.object(probe,"path",path),patch.object(probe,"DRAWS",2):
        probe.measure(i)

@functools.lru_cache(maxsize=1)
def bank():
    rows=[]
    for i in range(source.TRAIN):
        with gzip.open(path(i),"rb") as stream:rect=pickle.load(stream)
        if "ids" not in rect:continue
        r=source.read(i)
        assert r["choices"]==rect["ids"][:2] and r["outcomes"]==rect["outcomes"][:2]
        assert len(set(rect["ids"]))==4 and all(len(x)>=2 for x in rect["outcomes"])
        r["rectangle"]=rect
        rows.append(r)
    return rows

if __name__=="__main__":
    init()
    league.write_locked(OUT/"branch-inputs.json",dict(source=league.v1.filehash(source.OUT/"branch-inputs.json"),
                        protocol=league.v1.filehash(OUT/"protocol.md"),previous=league.v1.filehash(league.ROOT/"scripts/probe_mb_pair_interactions.py")))
    with ProcessPoolExecutor(40,mp_context=multiprocessing.get_context("spawn"),initializer=init) as pool:
        for count,_ in enumerate(pool.map(collect,range(source.TRAIN)),1):
            if count%40==0:print(count,"/",source.TRAIN,flush=True)

