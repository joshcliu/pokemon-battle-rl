"""Resolve the public numeric move request only when the fitted horizon rule uses move identity."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import mb_learned_horizon as horizon

ORIGINAL_POLICY=horizon.policy
ORIGINAL_FEATURES=horizon.features


def policy(arm,s,own,foe,audit):
    base=ORIGINAL_POLICY(arm,s,own,foe,audit)
    def act(match,view,raw):
        def features(turn,orders,values):
            if arm in (horizon.ARMS[0],horizon.ARMS[2]):
                return np.ones((len(orders),1))
            rendered=[]
            for order in orders:
                parts=[]
                for slot,part in enumerate(order.split(",")):
                    words=part.strip().split()
                    if len(words)>1 and words[0]=="move" and words[1].isdigit():
                        active=view._last_request["active"][slot]
                        index=int(words[1])-1
                        assert 0<=index<len(active["moves"])
                        words[1]=active["moves"][index]["id"]
                        with (horizon.RUN/"public-slot-orders.jsonl").open("a") as f:
                            f.write(json.dumps(dict(turn=turn,slot=slot,order=part,move=words[1]))+"\n")
                    parts.append(" ".join(words))
                rendered.append(",".join(parts))
            return ORIGINAL_FEATURES(turn,rendered,values)
        with patch.object(horizon,"features",features):return base(match,view,raw)
    return act


def trial(t):
    with patch.object(horizon,"policy",policy):ORIGINAL_TRIAL(t)


def play(t):
    with patch.object(horizon,"policy",policy):horizon.play(t)


ORIGINAL_TRIAL=horizon.trial


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("plan","select","screen"))
    ap.add_argument("--jobs",type=int,default=24);a=ap.parse_args();horizon.data.init()
    if a.stage=="plan":
        retained={str(p.relative_to(horizon.RUN)):horizon.league.v1.filehash(p)
                  for p in sorted((horizon.RUN/"validation").glob("*/*.json"))}
        failures=[(r["index"],j,arm) for r in horizon.data.fixture_bank() if r["validation"]
                  for j in (0,1) for arm in horizon.ARMS if not horizon.path(r,j,arm).exists()]
        horizon.league.write_locked(horizon.OUT/"selection-recovery.json",dict(retained=retained,missing=failures,
            implementation=horizon.league.v1.filehash(Path(__file__)),previous_error="Unknown move: 1",
            change="Constant and last-turn rules have no move inputs. For the conditional rule a numeric move is resolved using the public active slot's move request."))
        print("retained",len(retained),"missing",failures)
    elif a.stage=="select":
        with patch.object(horizon,"trial",trial):horizon.select(a.jobs)
        for rel,sha in horizon.data.read(horizon.OUT/"selection-recovery.json")["retained"].items():
            assert horizon.league.v1.filehash(horizon.RUN/rel)==sha
    else:
        arm=horizon.data.read(horizon.OUT/"selection.json")["selected"]
        gate=horizon.league_eval
        with patch.object(gate,"OUT",horizon.OUT),patch.object(gate,"ARM",arm),patch.object(gate,"play",play),patch.object(gate,"version",horizon.version):
            gate.screen(a.jobs)

