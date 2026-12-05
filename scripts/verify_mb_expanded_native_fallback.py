"""Record the unscored-root repair and replay 20 already completed full games."""
import argparse
from pathlib import Path
from unittest.mock import patch

import eval_mb_expanded_joint_selector as ev
from mb_expanded_fallback_receipt import verify_manifest

s, data, league, OUT, RUN = ev.s, ev.data, ev.league, ev.OUT, ev.RUN


def receipt():
    cfg=data.read(OUT/"inputs.json")
    changes={}
    for f in (Path(ev.__file__),Path(ev.study.__file__)):
        old=OUT/"registered-source"/f.name
        rel=str(f.relative_to(data.ROOT))
        digest=league.v1.filehash(old)
        assert digest==cfg["hashes"][rel]
        changes[rel]=dict(archive=str(old.relative_to(data.ROOT)),before=digest,after=league.v1.filehash(f))
    open_games=[dict(arm=a,index=r["index"],direction=r["direction"],op=r["op"],seed=r["seed"])
                for a in ev.ARMS[1:] for r in cfg["matrix"] if not ev.path(r,a).exists()]
    assert len(open_games)==9 and len({(r["index"],r["direction"]) for r in open_games})==3
    league.write_locked(OUT/"fallback-repair.json",dict(changes=changes,missing=open_games,
        cause="Search supplied a legal fallback without a scored candidate list. Retain that move on an unscored turn.",
        helper=league.v1.filehash(data.ROOT/"scripts/mb_expanded_fallback_receipt.py")))
    verify_manifest(OUT,cfg["hashes"])


def duplicate(job):
    runner=s.old.exp.games
    with patch.object(runner,"RUN",RUN/"repair-replay"),patch.object(runner,"policy",ev.study.policy):
        runner.game(job)


def parity():
    cfg=data.read(OUT/"inputs.json")
    verify_manifest(OUT,cfg["hashes"])
    chosen=[]
    for k in data.SEEDS:
        for j,op in enumerate(league.OPPONENTS):
            a=ev.ARMS[1+(j+k-2)%4]
            r=next(z for z in cfg["matrix"] if z["seed"]==k and z["op"]==op and ev.path(z,a).exists())
            chosen.append((r,a))
    s.old.exp.pool(duplicate,chosen,16)
    results=[]
    for r,a in chosen:
        f=ev.path(r,a);g=RUN/"repair-replay"/f.relative_to(RUN)
        first,second=data.read(f),data.read(g)
        for key in ("lineup","opp_lineup","digest","score","audit"):
            assert first[key]==second[key]
        results.append(dict(index=r["index"],direction=r["direction"],seed=r["seed"],op=r["op"],arm=a,digest=first["digest"]))
    league.write_locked(OUT/"repair-parity.json",dict(fixtures=results))
    print("Verified 20 native transcripts, including each checkpoint/opponent stratum and all four treatments.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=("receipt","parity"))
    args=parser.parse_args();data.init()
    (receipt if args.stage=="receipt" else parity)()

