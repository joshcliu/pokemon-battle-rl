"""Resume the fitting games with the previously used undefined-double-pass forecast rule."""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import mb_joint_policy_calibration as study
import mb_pair_forecast_compat as compat
from mb_continuation_ablation import Hybrid


def init():
    study.data.old.probe.init()
    forecast=Hybrid.forecast
    original=compat.continuation.text_choice
    def text_choice(view,action):
        try:return original(view,action)
        except ValueError as exc:
            if list(action)!=[0,0] or "pass and /choose pass are incompatible" not in str(exc):raise
            with (study.RUN/"fitting-double-pass.jsonl").open("a") as f:
                f.write(json.dumps(dict(pid=os.getpid(),turn=view.turn,action=[0,0]))+"\n")
            raise compat.UnknownDummy("simulated BC reply proposed an incompatible double pass") from exc
    def checked(service,*args,**kwargs):
        with patch.object(compat.continuation,"text_choice",text_choice):
            return forecast(service,*args,**kwargs)
    Hybrid.forecast=checked


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--jobs",type=int,default=24);args=ap.parse_args()
    study.league.write_locked(study.OUT/"training-recovery.json",dict(
        script=study.league.v1.filehash(Path(__file__)),original=study.league.v1.filehash(study.OUT/"inputs.json"),
        original_exit=int((study.RUN/"train.status").read_text()),scope="Undefined double pass inside a hypothetical BC continuation during fitting and fitting-roster selection. An undefined forecast receives the pre-existing prior fallback. Completed games retained. Frozen development evaluator unchanged."))
    init();study.data.init=init;study.train(args.jobs)

