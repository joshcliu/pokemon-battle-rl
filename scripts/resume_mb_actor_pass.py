"""Recover a BC continuation that requests a pass for a live simulated Pokémon."""
import argparse
import json
import re
from pathlib import Path
from unittest.mock import patch

import resume_mb_actor_targets as targets

study = targets.study
recovered = targets.recovered
BAD_PASS = re.compile(r"Can't pass: Your [^\r\n]+ must make a move \(or switch\)")


def init():
    targets.init()
    original = study.Hybrid.call
    def checked(service, packet):
        try:
            return original(service, packet)
        except RuntimeError as exc:
            message = str(exc)
            if "actions" not in packet or "Continuation rejected:" not in message or not BAD_PASS.search(message):
                raise
            with (study.RUN / "invalid-hypothetical-pass.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(task=recovered.ACTIVE,error=message.splitlines()[0]))+"\n")
            raise recovered.compat.UnknownDummy("The simulated BC actor attempted to pass a mandatory live move") from exc
    study.Hybrid.call = checked


def plan():
    assert int((study.RUN / "collect3.status").read_text()) != 0
    errors = [json.loads(line) for line in (study.RUN/"recovery-errors.jsonl").read_text().splitlines()]
    assert any(BAD_PASS.search(q["error"]) for q in errors)
    keep = {str(p.relative_to(study.RUN)):study.league.v1.filehash(p) for p in (study.RUN/"rollouts").glob("*/*.pkl.gz")}
    study.league.write_locked(study.OUT/"pass-recovery.json",dict(retained=keep,failed=[q for q in errors if q["task"][2]==3],
            sources={str(p.relative_to(study.data.ROOT)):study.league.v1.filehash(p) for p in (Path(__file__),Path(targets.__file__))},
            scope="Only an explicit rejected pass for a live simulated slot takes the existing no-world fallback. Rerun the uncompleted games at their locked seeds and preserve every completed rollout."))
    print("Retained",len(keep),"completed shards",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("smoke","plan","collect"))
    parser.add_argument("--update",type=int,default=3)
    parser.add_argument("--jobs",type=int,default=20)
    args=parser.parse_args()
    if args.stage=="smoke":
        init()
        dest=study.RUN/"diagnostics"/"recovered-2-3-21-pass.pkl.gz"
        with patch.object(study,"shardfile",lambda *_:dest):
            recovered.run_one((2,study.ARMS[0],3,21))
        games=study.data.load_gzip(dest)
        assert len(games)==study.SHARD and all(g["reward"] in (-1,0,1) for g in games)
        print("Completed the original four games",flush=True)
    elif args.stage=="plan":
        plan()
    else:
        with patch.object(recovered,"init",init):
            recovered.collect(args.update,args.jobs)
        for p,sha in study.data.read(study.OUT/"pass-recovery.json")["retained"].items():
            assert study.league.v1.filehash(study.RUN/p)==sha

