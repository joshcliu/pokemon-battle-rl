"""Recover a rejected command in a speculative rival continuation on training rosters."""
import argparse
import functools
import json
from pathlib import Path
from unittest.mock import patch

import mb_replacement_policy as study
import mb_pair_forecast_compat as compat
from mb_continuation_ablation import Hybrid

COLLECT=study.collect
FINISH=study.finish


def checked(task, stage):
    previous=Hybrid.call
    def call(service,packet):
        try:return previous(service,packet)
        except RuntimeError as error:
            message=str(error)
            if "actions" not in packet or "Continuation rejected:" not in message or "You sent more choices than unfainted Pokémon" not in message:raise
            with (study.RUN/"undefined-hypothetical-requests.jsonl").open("a") as f:
                f.write(json.dumps(dict(stage=stage,fixture=task[0]["index"] if stage=="roots" else task[0],
                    rep=task[1],error=message.splitlines()[0]))+"\n")
            raise compat.UnknownDummy("hypothetical continuation requested more orders than live slots") from error
    with patch.object(Hybrid,"call",call):
        if stage=="roots":
            COLLECT(task)
        else:
            factory=study.data.old.probe.branch_match
            with patch.object(study.data.old.probe,"branch_match",factory.__wrapped__):FINISH(task)


def run(stage,jobs):
    field="collect" if stage=="roots" else "finish";folder=study.RUN/("roots" if stage=="roots" else "endings")
    existing={p.name:study.league.v1.filehash(p) for p in sorted(folder.glob("*.pkl.gz" if stage=="roots" else "*.json"))}
    refs=[Path(__file__),study.OUT/"inputs.json",Path(compat.__file__)]
    study.league.write_locked(study.OUT/f"{stage}-recovery.json",dict(retained=existing,
        files={str(f.relative_to(study.data.ROOT)):study.league.v1.filehash(f) for f in refs}))
    with patch.object(study,field,functools.partial(checked,stage=stage)):study.run(stage,jobs)
    assert all(study.league.v1.filehash(folder/f)==sha for f,sha in existing.items())


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("roots","endings"));p.add_argument("--jobs",type=int,default=20)
    a=p.parse_args();run(a.stage,a.jobs)

