"""Recover speculative continuations whose chosen target no longer exists in that world."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import resume_mb_natural_actor_ppo as recovered

study=recovered.study
MASK_INIT=recovered.init


def init():
    MASK_INIT()
    original=study.Hybrid.call
    def call(service,packet):
        try:return original(service,packet)
        except RuntimeError as exc:
            msg=str(exc)
            if not ("actions" in packet and "Continuation rejected:" in msg and "Can't move: Invalid target for " in msg):
                raise
            with (study.RUN/"invalid-hypothetical-target.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(task=recovered.ACTIVE,error=msg.splitlines()[0]))+"\n")
            raise recovered.compat.UnknownDummy("chosen target was illegal in the simulated BC continuation") from exc
    study.Hybrid.call=call


def plan():
    existing={str(p.relative_to(study.RUN)):study.league.v1.filehash(p) for p in sorted((study.RUN/"rollouts").glob("*/*.pkl.gz"))}
    errors=[json.loads(x) for x in (study.RUN/"recovery-errors.jsonl").read_text().splitlines()]
    assert any("Invalid target for " in x["error"] for x in errors)
    study.league.write_locked(study.OUT/"target-recovery.json",dict(retained=existing,diagnoses=errors,
        sources={str(p.relative_to(study.data.ROOT)):study.league.v1.filehash(p) for p in (Path(__file__),Path(recovered.__file__))},
        scope="Only an explicitly rejected target inside a speculative BC continuation receives the archived no-world fallback. Fresh workers resume uncompleted real games from the locked seeds."))
    print("retained",len(existing),"shards",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("collect","plan","smoke"));ap.add_argument("--update",type=int,default=0)
    ap.add_argument("--jobs",type=int,default=44);args=ap.parse_args()
    if args.stage=="plan":plan()
    elif args.stage=="smoke":
        init()
        with patch.object(study,"shardfile",lambda *_:study.RUN/"diagnostics"/"recovered-2-0-48-target.pkl.gz"):
            recovered.run_one((2,study.ARMS[0],0,48))
        print("completed original target fixture",flush=True)
    else:
        with patch.object(recovered,"init",init):recovered.collect(args.update,args.jobs)
        for p,sha in study.data.read(study.OUT/"target-recovery.json")["retained"].items():
            assert study.league.v1.filehash(study.RUN/p)==sha

