"""Replay the deployed search shortlist to separate proposal coverage from move selection."""
import argparse
import hashlib
import json
import multiprocessing
import struct
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import measure_mb_continuation_credit as probe
import measure_mb_search_action_reference as reference
from vgc_posttrain import batch_obs,players

NAME="sketch5-mb-shortlist-audit"
OUT=probe.league.ROOT/"results"/NAME
RUN=probe.league.ROOT/"runs"/NAME


def read(path):
    return json.loads(path.read_text())


@torch.no_grad()
def collect(spec):
    row,root_index,ref=spec
    index=row["index"]
    dest=RUN/"rows"/f"{index}.json"
    if dest.exists():return
    game=probe.read(index)
    root=game["rows"][root_index]
    own,foe,seat,op,seed,sim,_=probe.data.fixture(index)
    setup=(own,foe,sim,seat)
    # Public preview preparation also seeds the shared BC opponent. Reset the real fixture afterwards.
    play=probe.league.battle_policy("heuristic",seed,own,foe,"candidate")
    with patch.object(probe,"RUN",RUN):game_match=probe.branch_match()
    game_match.opponent=players()[1]
    probe.league.league_opponent(game_match,op,own,foe)
    game_match.reset(*setup,preview="native")
    actor=probe.expert.policy(seed,2)
    rng=torch.Generator().manual_seed(sim+1020)
    for _ in range(root["request"]):
        pairs,scores=probe.expert.prior_scores(actor,batch_obs(game_match.obs()),game_match.view,seed)
        ix=torch.multinomial(torch.from_numpy(scores/1.5).softmax(0),1,generator=rng).item()
        assert not game_match.step(pairs[ix].tolist())[0]
    np.testing.assert_array_equal(game_match.obs()["observation"],root["obs"])
    original=probe.league.plan
    recording={}
    def record(*args):
        out=original(*args)
        recording.update(out)
        return out
    with patch.object(probe.league,"plan",record):
        actual=tuple(play(game_match,game_match.view,batch_obs(game_match.obs())))
    assert actual==tuple(ref["parent_action"])
    ids=recording["ids"]
    searched=[actual] if ids is None else [tuple(x) for x in recording["pairs"][ids].tolist()]
    assert actual in searched
    shortlist=[actual]+[x for x in searched if x!=actual]
    measured=[tuple(p) for p in root["actions"].tolist()]
    union=shortlist+[x for x in measured if x not in shortlist]
    assert len(set(union))==len(union)
    orders=[probe.expert.text_choice(game_match.view,list(a)).removeprefix("/choose ") for a in union]
    known={a:list(v) for a,v in zip(measured,zip(*row["deployed"]),strict=True)}
    known[actual]=ref["deployed"]
    prefix=game_match.battle.input_log[2:].copy()
    fresh=0
    for action in union:
        if action in known:continue
        y=[]
        for draw in range(6):
            game_match.reset(*setup,preview="native")
            assert [game_match.lineup,game_match.opponent.lineup]==row["lineups"]
            for step in prefix:game_match.battle.step(step["choices"])
            np.testing.assert_array_equal(game_match.obs()["observation"],root["obs"])
            key=hashlib.sha256(f"deployed-credit-{sim}-{root['request']}-{draw}".encode()).digest()
            game_match.battle._call(dict(op="reseed",seed=list(struct.unpack("<4H",key[:8]))))
            game_match.opponent.generator.manual_seed(sim+2250031+draw*153321)
            done,reward=game_match.step(list(action))
            while not done:done,reward=game_match.step(play(game_match,game_match.view,batch_obs(game_match.obs())))
            y.append((reward+1)/2)
        known[action]=y
        fresh+=len(y)
    result={k:row[k] for k in ("own","foe","lineups","opponent","seat","index","sim","turn","seed","request")}
    result.update(actions=union,orders=orders,shortlist_size=len(shortlist),searchable=ids is not None,
                  four_indices=[union.index(x) for x in measured],terminal=[known[x] for x in union],new_games=fresh)
    probe.league.v1.save(dest,result)


def summarize(rows):
    weights=read(probe.league.OUT/"weights.json")["weights"]
    metrics=[]
    overlap=0
    for r in rows:
        y=np.asarray(r["terminal"])
        width=r["shortlist_size"]
        overlap+=sum(i<width for i in r["four_indices"])
        changes=[]
        for choose,test in ((slice(0,3),slice(3,6)),(slice(3,6),slice(0,3))):
            train=y[:,choose].mean(1)
            held=y[:,test].mean(1)
            inside=train[:width].argmax()
            expanded=train.argmax()
            changes.append([held[inside]-held[0],held[expanded]-held[inside],held[expanded]-held[0],
                            inside!=0,expanded>=width])
        metrics.append(np.mean(changes,axis=0))
    matrix=np.asarray(metrics)
    rng=np.random.default_rng(7920604)
    totals=np.zeros(5)
    boot=np.zeros((20000,5))
    by_op={}
    for op,w in weights.items():
        block=matrix[[r["opponent"]==op for r in rows]]
        totals+=w*block.mean(0)
        by_op[op]=block.mean(0).tolist()
        boot+=w*block[rng.choice(len(block),size=(len(boot),len(block)))].mean(1)
    labels=("within_search_vs_parent","expanded_minus_within","expanded_vs_parent","within_changes","expanded_selects_outside")
    metrics={name:dict(gain=float(totals[k]),paired_95=np.quantile(boot[:,k],[.025,.975]).tolist(),
                       by_opponent={op:vals[k] for op,vals in by_op.items()}) for k,name in enumerate(labels)}
    result=dict(positions=len(rows),searchable=sum(r["searchable"] for r in rows),four_in_shortlist=overlap,
                terminal_games=sum(6*len(r["terminal"]) for r in rows),fresh_finishes=sum(r["new_games"] for r in rows),
                metrics=metrics,fixtures=rows)
    probe.league.v1.save(OUT/"results.json",result)
    print({k:v for k,v in result.items() if k!="fixtures"},flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--jobs",type=int,default=8)
    ap.add_argument("--smoke",action="store_true")
    args=ap.parse_args()
    probe.init()
    with patch.object(probe,"RUN",RUN):bridge=probe.write_bridge()
    rows=read(probe.OUT/"transfer.json")["records"]
    roots=dict(read(probe.OUT/"inputs.json")["cases"])
    refs={r["index"]:r for r in read(reference.OUT/"reference.json")["cases"]}
    files=(Path(__file__),bridge,probe.OUT/"transfer.json",reference.OUT/"reference.json",OUT/"protocol.md")
    probe.league.write_locked(OUT/"inputs-v2.json",dict(cases=sorted(roots.items()),previous=probe.league.v1.filehash(OUT/"inputs.json"),
        fix="Prepare the public search prior before resetting the fixture. Every cached row already passed the public observation and searched command checks and used explicit terminal seeds.",
        hashes={str(p.relative_to(probe.league.ROOT)):probe.league.v1.filehash(p) for p in files}))
    specs=[(r,roots[r["index"]],refs[r["index"]]) for r in rows]
    if args.smoke:
        collect(specs[0])
        return
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=probe.init) as pool:
        for n,_ in enumerate(pool.map(collect,specs),1):
            if n%5==0:print(n,"/",len(specs),flush=True)
    summarize([read(RUN/"rows"/f"{r['index']}.json") for r in rows])


if __name__=="__main__":main()

