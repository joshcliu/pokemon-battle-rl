"""Restore publicly identified Choice and Encore move locks for the frozen PPO proposer."""
import argparse
import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
from poke_env.data import to_id_str

import mb_onpolicy_search_credit as ongoing

prior=ongoing.prior
data,s,league=ongoing.data,ongoing.s,ongoing.league
fallen=ongoing.archived.prior.fallen.study
NAME="sketch5-mb-public-move-locks"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
BASE,CHOICE,ENCORE,BOTH=prior.JOINT,"publicchoicelock","publicencoreremaining","publicbothmovelocks"
ARMS=(BASE,CHOICE,ENCORE,BOTH)


@lru_cache(maxsize=4)
def helper(arm):
    src=(fallen.RUN/(fallen.STATE+".cjs")).read_text()
    marker="  if(visible.protect>0) {"
    assert src.count(marker)==1
    extra=[]
    if arm in (CHOICE,BOTH):
        extra.extend(["  if (visible.choiceLock && p.getItem().isChoice && p.hasMove(visible.choiceLock)) {",
                      "    const c=b.dex.conditions.get('choicelock');",
                      "    const st=b.initEffectState({id:c.id,target:p,move:visible.choiceLock});",
                      "    p.volatiles[c.id]=st; b.singleEvent('DisableMove',c,st,p);","  }"])
    if arm in (ENCORE,BOTH):
        extra.extend(["  if (visible.publicEncore && p.hasMove(visible.publicEncore.move)) {",
                      "    const c=b.dex.conditions.get('encore');",
                      "    const st=b.initEffectState({id:c.id,target:p,move:visible.publicEncore.move,duration:visible.publicEncore.duration});",
                      "    p.volatiles[c.id]=st; b.singleEvent('DisableMove',c,st,p);","  }"])
    if extra:src=src.replace(marker,"\n".join([*extra,marker]))
    dest=RUN/f"{arm}.cjs";tmp=dest.with_suffix(f".{os.getpid()}.tmp");tmp.write_text(src);tmp.replace(dest)
    return dest


@lru_cache(maxsize=3)
def service(arm):
    with patch.object(fallen.decoder.data,"helper",lambda:helper(arm)):return fallen.decoder.data.Service()


class PublicHistory:
    def __init__(self):
        self.read=0;self.turn=0;self.slots={};self.acted=set()

    def advance(self,log):
        # Only public event types and the displayed combatant slot/name enter a prediction.
        for line in log[self.read:]:
            fields=line.split("|")
            if len(fields)<3:continue
            tag=fields[1]
            if tag=="turn":
                self.turn=int(fields[2]);self.acted.clear();continue
            if tag not in ("switch","drag","replace","faint","cant","move","-item","-enditem","-start","-end"):continue
            who=fields[2].split(": ",1)
            if len(who)!=2:continue
            slot,name=who[0],to_id_str(who[1])
            if tag in ("switch","drag","replace"):
                self.slots[slot]=dict(name=name,last="",scarf="",encore=None)
                self.acted.add(slot);continue
            record=self.slots.get(slot)
            if not record or record["name"]!=name:continue
            if tag=="faint":self.slots.pop(slot);continue
            if tag=="cant":self.acted.add(slot);continue
            if len(fields)<4:continue
            value=to_id_str(fields[3])
            if tag=="move":
                self.acted.add(slot)
                if any(x.startswith("[from]") for x in fields[4:]):
                    record["scarf"]="";record["last"]="";continue
                record["scarf"]=record["last"]=value
            elif tag in ("-item","-enditem"):record["scarf"]=""
            elif value=="encore":
                if tag=="-end":record["encore"]=None
                elif tag=="-start" and record["last"]:
                    record["encore"]=(record["last"],self.turn,3+int(slot in self.acted))
        self.read=len(log)

    def locks(self,view,side,j,p):
        if p is None or p.fainted:return {}
        slot=side+("a","b")[j];q=self.slots.get(slot)
        if not q or q["name"]!=to_id_str(p.name):return {}
        out={}
        if p.item in ("choicescarf","choiceband","choicespecs") and q["scarf"] in p.moves and p.last_move and p.last_move.id==q["scarf"]:
            if p.ability!="klutz" and not any(f.name=="MAGIC_ROOM" for f in view.fields):out["choiceLock"]=q["scarf"]
        if q["encore"] and any(e.name=="ENCORE" for e in p.effects):
            move,start,length=q["encore"];left=length-(view.turn-start)
            if move in p.moves and 1<=left<=3:out["publicEncore"]=dict(move=move,duration=left)
        return out


def policy(seed,arm,own,foe,audit):
    if arm==BASE:ref=prior.policy(seed,BASE,own,foe,audit)
    else:
        def engine(a):
            assert a==fallen.STATE
            return service(arm)
        with patch.object(fallen,"backend",engine):ref=prior.policy(seed,BASE,own,foe,audit)
    history=PublicHistory()
    def play(m,view,raw):
        history.advance(m.battle.log)
        restrictions=[]
        for side,mons in ((view.player_role,view.active_pokemon),(view.opponent_role,view.opponent_active_pokemon)):
            restrictions.append([history.locks(view,side,j,p) for j,p in enumerate(mons)])
        for i,group in enumerate(restrictions):
            for j,row in enumerate(group):
                for key,locked in row.items():
                    move=locked if key=="choiceLock" else locked["move"]
                    audit[f"{key}_side{i}"]=audit.get(f"{key}_side{i}",0)+1
                    if i or any(view.force_switch):continue
                    legal={mv.id for mv in view.available_moves[j]}
                    if not legal:continue
                    audit[f"{key}_checks"]=audit.get(f"{key}_checks",0)+1
                    if legal=={"struggle"}:audit[f"{key}_struggle"]=audit.get(f"{key}_struggle",0)+1
                    if legal-{move,"struggle"}:
                        audit[f"{key}_mismatch"]=audit.get(f"{key}_mismatch",0)+1
                        if f"{key}_first_error" not in audit:audit[f"{key}_first_error"]=dict(turn=view.turn,move=move,allowed=sorted(legal))
        if arm==BASE:return ref(m,view,raw)
        original=s.ei.projection
        def projection(v):
            obj=original(v)
            for i,k in enumerate(("own","foe")):
                for j,p in enumerate(obj[k]):
                    if not p:continue
                    for tag,val in restrictions[i][j].items():
                        if (tag=="choiceLock" and arm in (CHOICE,BOTH)) or (tag=="publicEncore" and arm in (ENCORE,BOTH)):p[tag]=val
            return obj
        with patch.object(s.ei,"projection",projection):return ref(m,view,raw)
    return play


def lock():
    prev=data.read(ongoing.OUT/"inputs.json");pool=data.read(s.OUT/"inputs.json")["validation_teams"]
    groups=[prev["matrix"],data.fixture_bank(),s.old.base.matrix(),s.old.matrix(),s.prior.fresh_matrix(),
            data.read(ongoing.source.parent.OUT/"native-order-lock.json")["matrix"]]
    for folder in (prior.OUT,prior.width.OUT,prior.heads.OUT,ongoing.source.OUT,ongoing.archived.prior.OUT,
                   ongoing.archived.prior.fallen.OUT,ongoing.archived.prior.conservative.OUT,ongoing.source.incumbent.study.OUT,s.OUT,ongoing.source.recent.OUT):
        d=data.read(folder/"inputs.json");groups.extend(d[k] for k in ("cases","matrix") if k in d)
    used={tuple(sorted((r["own"],r["foe"]))) for group in groups for r in group}
    rng=np.random.default_rng(53827418);matrix=[]
    for i in range(64):
        for _ in range(100000):
            a,b=rng.choice(pool,2,replace=False).tolist();pair=tuple(sorted((a,b)))
            if pair not in used:break
        else:raise ValueError("insufficient fresh validation pairings")
        used.add(pair)
        for j,(own,foe) in enumerate(((a,b),(b,a))):
            matrix.append(dict(prev["matrix"][2*i+j],own=own,foe=foe,sim=1945000000+37*i+j))
    refs=[Path(__file__),OUT/"protocol.md",data.ROOT/"simulator/check_mb_public_move_locks.cjs",*(helper(a) for a in ARMS)]
    cmd=[fallen.decoder.data.node_binary(),str(refs[2]),str(fallen.decoder.data.CACHE/"showdown"),*[str(f) for f in refs[3:]]]
    proof=subprocess.run(cmd,check=True,capture_output=True,text=True)
    league.write_locked(OUT/"native-requests.json",json.loads(proof.stdout))
    league.write_locked(OUT/"inputs.json",dict(matrix=matrix,hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs}))


if __name__=="__main__":
    data.init();RUN.mkdir(parents=True,exist_ok=True);lock()

