"""Restore publicly known faint counts in PPO-guided simulations and move priorities."""
import argparse
import inspect
import os
import subprocess
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np

import eval_mb_champion_proposal_coverage as baseline
import mb_mechanics_es as mechanics
import mb_reply_decode as decoder

parent=baseline.study
s,data,league=baseline.s,baseline.data,baseline.league
NAME="sketch5-mb-fallen-allies"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
BASE,STATE,RANK,BOTH=parent.BASE,"nativefallencounter","rankfallenpower","nativeandrankfallen"
ARMS=(BASE,STATE,RANK,BOTH)


@lru_cache(maxsize=4)
def helper(arm):
    source=decoder.helper("modalreply").read_text()
    old="    side.pokemonLeft=mons.filter(Boolean).length;"
    new=old+"\n    if(pos.bench) side.totalFainted = 4-side.pokemonLeft;"
    assert source.count(old)==1
    if arm in (STATE,BOTH):source=source.replace(old,new)
    old="(.44*move.basePower*ratio+2)"
    new="(.44*(move.id==='lastrespects' ? 50*(1+4-p.side.pokemonLeft) : move.basePower)*ratio+2)"
    assert source.count(old)==1
    if arm in (RANK,BOTH):source=source.replace(old,new)
    dest=RUN/f"{arm}.cjs"
    tmp=dest.with_suffix(f".{os.getpid()}.pending")
    tmp.write_text(source);tmp.replace(dest)
    return dest


@lru_cache(maxsize=4)
def backend(arm):
    with patch.object(decoder.data,"helper",lambda:helper(arm)):
        return decoder.data.Service()


@lru_cache(maxsize=1)
def ranked():
    orig=inspect.getsource(mechanics.mechanics)
    before="bp = 50  # unknown faint count is left to the PPO representation"
    after="roster = view.team if any(v is m for v in view.team.values()) else view.opponent_team\n            bp = 50 * (1 + sum(v.fainted for v in roster.values()))"
    assert orig.count(before)==1
    ns={};exec(compile(orig.replace(before,after),"<public-fainted-mechanics>","exec"),vars(mechanics),ns)
    return ns["mechanics"]


def policy(seed,arm,own,foe,audit):
    if arm==BASE:return parent.incumbent.policy(seed,BASE,own,foe,audit)
    called=[]
    def service(label):
        assert label=="modalreply";called.append(label)
        return backend(arm)
    with patch.object(decoder,"backend",service):
        ref=parent.incumbent.policy(seed,BASE,own,foe,audit)
    assert called==["modalreply"],called
    def play(m,view,raw):
        audit["requests_seen"]=audit.get("requests_seen",0)+1
        active=[(a,view.team) for a in view.active_pokemon if a]+[(a,view.opponent_team) for a in view.opponent_active_pokemon if a]
        affected=any("lastrespects" in mon.moves and any(p.fainted for p in team.values()) for mon,team in active)
        audit["active_power_changed"]=audit.get("active_power_changed",0)+int(affected)
        if arm in (RANK,BOTH):
            with patch.object(s.ei,"mechanics",ranked()):return ref(m,view,raw)
        return ref(m,view,raw)
    return play


def lock():
    inp=data.read(parent.OUT/"inputs.json");core=data.read(s.OUT/"inputs.json")
    covered=data.read(data.ROOT/"results/sketch5-mb-pessimistic-proposals/inputs.json")["matrix"]
    groups=[inp["cases"],inp["matrix"],covered,core["matrix"],core["cases"],data.read(parent.recent.OUT/"inputs.json")["matrix"],
            data.read(parent.incumbent.study.OUT/"inputs.json")["matrix"],data.read(parent.incumbent.study.OUT/"inputs.json")["cases"],
            data.read(parent.parent.OUT/"native-order-lock.json")["matrix"],data.fixture_bank(),s.old.base.matrix(),s.old.matrix(),s.prior.fresh_matrix()]
    used={tuple(sorted((r["own"],r["foe"]))) for rows in groups for r in rows}
    rng=np.random.default_rng(2819371);matrix=[]
    for i in range(64):
        for _ in range(100000):
            a,b=rng.choice(core["validation_teams"],2,replace=False).tolist();k=tuple(sorted((a,b)))
            if k not in used:break
        else:raise ValueError("no new validation pairs")
        used.add(k)
        for j,(own,foe) in enumerate(((a,b),(b,a))):
            matrix.append(dict(inp["matrix"][2*i+j],own=own,foe=foe,sim=1840730000+37*i+j))
    own=[data.ROOT/t for r in matrix for t in (r["own"],r["foe"])]
    assert not any("Revival Blessing" in p.read_text() for p in own)
    helpers=[helper(a) for a in ARMS]
    ranked()
    files=[Path(__file__),OUT/"protocol.md",parent.incumbent.study.OUT/"game-lock.json",data.ROOT/"scripts/eval_mb_fallen_allies.py",
           data.ROOT/"simulator/check_mb_fallen_allies.cjs",decoder.data.CACHE/"showdown/dist/data/moves.js",*helpers]
    league.write_locked(OUT/"inputs.json",dict(matrix=matrix,hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files}))
    subprocess.run([decoder.data.node_binary(),str(data.ROOT/"simulator/check_mb_fallen_allies.cjs"),str(decoder.data.CACHE/"showdown"),*[str(f) for f in helpers]],check=True)


if __name__=="__main__":
    data.init();RUN.mkdir(parents=True,exist_ok=True);lock()

