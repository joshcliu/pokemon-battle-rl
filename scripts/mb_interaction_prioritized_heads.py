"""Fit the same joint policies after changing only how their training turn is sampled."""
import argparse
import itertools
from pathlib import Path
from unittest.mock import patch

import numpy as np

import mb_joint_decision_sampling as pilot

previous = pilot.parent
data, s, league = pilot.data, pilot.s, pilot.league
NAME = "sketch5-mb-interaction-prioritized-heads"
OUT, RUN = data.ROOT/"results"/NAME, data.ROOT/"runs"/NAME
BASE, OLD = previous.BASE, previous.JOINT
SEPARATE, PROPOSE, JOINT = "targetedseparateheads", "targetedjointproposer", "targetedjointheads"
ARMS = BASE, OLD, SEPARATE, PROPOSE, JOINT


def lock():
    pool = set(data.read(s.OUT/"inputs.json")["validation_teams"])
    used = set()
    for file in sorted(data.ROOT.glob("results/sketch5-mb-*/inputs.json")):
        if file.parent == OUT:
            continue
        doc = data.read(file)
        if not isinstance(doc,dict):
            continue
        for key in ("matrix","cases"):
            if not isinstance(doc.get(key),list):
                continue
            for r in doc[key]:
                if isinstance(r,dict) and r.get("own") in pool and r.get("foe") in pool:
                    used.add(tuple(sorted((r["own"],r["foe"]))))
    unused = sorted(set(itertools.combinations(sorted(pool),2))-used)
    assert len(unused)>=64
    rng = np.random.default_rng(5729461)
    template = data.read(previous.OUT/"inputs.json")
    matrix=[]
    for i,num in enumerate(rng.permutation(len(unused))[:64]):
        a,b=unused[num]
        if rng.integers(2):
            a,b=b,a
        for d,(own,foe) in enumerate(((a,b),(b,a))):
            matrix.append(dict(template["matrix"][2*i+d],own=own,foe=foe,sim=1972000000+37*i+d))
    refs=[Path(__file__),Path(pilot.__file__),Path(previous.__file__),OUT/"protocol.md",previous.OUT/"inputs.json",pilot.OUT/"inputs.json"]
    league.write_locked(OUT/"inputs.json",dict(training=template["training"],matrix=matrix,unused_before_lock=len(unused),
        hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs}))


def gate():
    pilot_rows=data.read(pilot.OUT/"sampling.json")["fixtures"]
    old=sum(r["original"]["different"] for r in pilot_rows)
    new=sum(r["targeted"]["different"] for r in pilot_rows)
    eligible=sum(r["turn"] is not None for r in pilot_rows)
    go=bool(eligible>=32 and new>=12 and new>=2*old)
    league.write_locked(OUT/"decision.json",dict(proceed=go,eligible=eligible,old_signal=old,new_signal=new))
    return go


def fit_board(i):
    return RUN/"fitting"/f"{i}.pkl.gz"


def fit_target(i):
    return RUN/"fitting"/f"{i}.json"


def fit():
    rows=data.read(OUT/"inputs.json")["training"]
    choices=[]
    for r in rows:
        i=r["index"]
        candidate=data.load_gzip(pilot.boardpath(i))["board"]
        q=data.read(pilot.targetpath(i))
        board=candidate if candidate is not None else data.load_gzip(previous.board_path(i))
        outcomes=q if candidate is not None else data.read(previous.target_path(i))
        data.save_gzip(fit_board(i),{k:board[k] for k in ("p","c","actions","digest")})
        league.write_locked(fit_target(i),dict(index=i,digest=board["digest"],draws=outcomes["draws"],extra=q["extra"]))
        choices.append(dict(index=i,seed=r["seed"],op=r["op"],own=r["own"],foe=r["foe"],lineup=r["lineup"],opp_lineup=r["opp_lineup"],
                            sampled=candidate is not None,extra=q["extra"],turn=candidate["turn"] if candidate else None))
    league.write_locked(OUT/"boards.json",choices)
    with patch.object(previous,"OUT",OUT),patch.object(previous,"board_path",fit_board),patch.object(previous,"target_path",fit_target):
        for seed in data.SEEDS:
            previous.fit(seed)


def policy(seed,arm,own,foe,audit):
    if arm in (BASE,OLD):
        player=previous.Player(seed,own,foe,arm,audit)
    else:
        player=previous.Player(seed,own,foe,BASE,audit)
        player.arm={SEPARATE:previous.SEPARATE,PROPOSE:previous.PROPOSE,JOINT:previous.JOINT}[arm]
        fitted=previous.SEPARATE if arm==SEPARATE else previous.JOINT
        model=data.read(OUT/"models"/f"{fitted}-{seed}.json")
        player.params=(np.array(model["proposal"],np.float32),np.array(model["chooser"],np.float32))
    return lambda m,v,obs:player.play(m,v,obs)[0]


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("lock","gate","replay","ends","fit"))
    parser.add_argument("--jobs",type=int,default=30)
    args=parser.parse_args()
    data.init()
    if args.stage=="lock":
        lock()
    elif args.stage=="gate":
        gate()
    elif not data.read(OUT/"decision.json")["proceed"]:
        print("Pilot did not pass the predeclared feedback-density gate.",flush=True)
    elif args.stage=="fit":
        fit()
    else:
        rows=data.read(OUT/"inputs.json")["training"]
        worker,path=(pilot.replay,pilot.boardpath) if args.stage=="replay" else (pilot.endings,pilot.targetpath)
        s.old.exp.pool(worker,[r for r in rows if not path(r["index"]).exists()],args.jobs)
        assert all(path(r["index"]).exists() for r in rows)

