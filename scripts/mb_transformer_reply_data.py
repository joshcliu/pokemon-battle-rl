"""Reproduce the original games and cache public transformer tokens for both opposing Pokémon."""
import argparse
import functools
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_contextual_reply_learning as data
from vgc_posttrain import players

OUT=data.ROOT/"results/sketch5-mb-transformer-reply"
RUN=data.ROOT/"runs/sketch5-mb-transformer-reply"
BELIEFS=data.context.ei.public_beliefs


def path(r,rep):return RUN/"tokens"/f"{r['index']:03d}-{rep}.pkl.gz"


def context_inputs(tokens,raw):
    from vgc_bench.src.utils import glob_obs_len,side_obs_len
    raw=raw.reshape(len(raw),12,-1)
    flags=raw[:,:,-9:-7].transpose(1,2)
    active=[]
    for k in (0,6):
        ids=flags[:,:,k:k+6]
        active.append(torch.where(ids.amax(2)>0,ids.argmax(2)+k+1,13))
    slots=torch.cat(active,dim=1)
    move_ids=raw[:,:6,glob_obs_len+side_obs_len+2:glob_obs_len+side_obs_len+6].long()
    assert tokens.shape[1]==13 and (move_ids>=0).all()
    return tokens,slots,move_ids


def intercept(view,pos,prior,n,callback):
    policy=players()[0].policy
    get=policy.get_logits
    kept=[]
    def record(raw,*args,**kwargs):
        with policy.pi_features_extractor.pokemon_encoder.register_forward_hook(lambda mod,arg,out:kept.append(out)):
            result=get(raw,*args,**kwargs)
        assert len(kept)==1
        return callback(context_inputs(kept[0],raw["observation"]),result)
    with patch.object(policy,"get_logits",record):
        return BELIEFS(view,pos,prior,n)


@torch.no_grad()
def collect(task):
    r,rep=task;dest=path(r,rep)
    if dest.exists():return
    archived=data.load_gzip(data.filename(r,rep))
    own,foe,seed,side,sim,op=(archived[k] for k in ("own","foe","seed","seat","sim","op"))
    actor=data.context.policy(seed,own,foe,"heuristic")
    m=data.Match();data.league.league_opponent(m,op,own,foe)
    m.reset(own,foe,sim,side,preview="native")
    assert (m.lineup,m.opponent.lineup)==(archived["lineup"],archived["opponent_lineup"])
    torch.manual_seed(sim+700000000)
    eligible={p["request"]:p for p in archived["rows"]};records=[];request=0
    while True:
        if request in eligible:
            row=eligible[request]
            def record(inputs,result):
                T,S,M=inputs
                logits=result[0].reshape(len(T),2,-1).numpy()
                ids=row["ids"]
                observed=np.take_along_axis(logits,ids.astype(int).clip(min=0),axis=2).astype(np.float16)
                assert (observed[ids>=0]==row["prior"][ids>=0]).all()
                records.append(dict(request=request,tokens=T.numpy().astype(np.float16),slots=S.numpy().astype(np.int8),
                                    moves=M.numpy().astype(np.int32)))
                return result
            with patch.object(data.context.ei,"public_beliefs",lambda *a:intercept(*a,record)):
                action=actor(m,m.view,data.batch_obs(m.obs()))
            assert action==row["actor"] and m.battle.turn==row["turn"]
        else:action=actor(m,m.view,data.batch_obs(m.obs()))
        done,reward=m.step(action);request+=1
        if done:break
    assert reward==archived["reward"] and m.battle.turn==archived["turns"] and len(records)==len(eligible)
    data.save_gzip(dest,dict(index=r["index"],rep=rep,sim=sim,rows=records))


def main(jobs):
    data.init()
    refs=(Path(__file__),data.OUT/"collection-inputs-v2.json",data.OUT/"data.json",OUT/"protocol.md")
    data.league.write_locked(OUT/"collection.json",{str(p.relative_to(data.ROOT)):data.league.v1.filehash(p) for p in refs})
    games=[(r,j) for r in data.fixture_bank() for j in range(2)]
    todo=[g for g in games if not path(*g).exists()]
    rng=np.random.default_rng(792331)
    with ProcessPoolExecutor(jobs,mp_context=multiprocessing.get_context("spawn"),initializer=data.init) as pool:
        for i,_ in enumerate(pool.map(collect,[todo[int(k)] for k in rng.permutation(len(todo))]),1):
            if i%64==0 or i==len(todo):print(i,"/",len(todo),flush=True)
    table=[dict(index=r["index"],rep=j,rows=len(data.load_gzip(path(r,j))["rows"]),sha256=data.league.v1.filehash(path(r,j))) for r,j in games]
    assert sum(v["rows"] for v in table)==data.read(data.OUT/"data.json")["positions"]
    data.league.v1.save(OUT/"tokens.json",dict(games=table))


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--jobs",type=int,default=16)
    main(ap.parse_args().jobs)

