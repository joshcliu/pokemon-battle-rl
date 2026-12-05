"""Handle the frozen search simulator's fainted dummy only while parsing forecast frames."""
import atexit
import os
import re
import sys
from unittest.mock import patch

import mb_neural_continuations as continuation
from mb_continuation_ablation import Hybrid
from poke_env.battle import DoubleBattle

original_target = DoubleBattle._get_target_mon
original_frame = continuation.parse_frame
original_forecast = Hybrid.forecast

class UnknownDummy(Exception):
    pass

def target(view, pokemon, target_type, target_str):
    try:
        return original_target(view,pokemon,target_type,target_str)
    except ValueError as exc:
        match = re.fullmatch(r"(p[12])[ab]?: Magikarp",target_str or "")
        if not match or "cannot add" not in str(exc):raise
        roster = view.team if match[1]==view.player_role else view.opponent_team
        if any(mon.identifies_as("Magikarp") for mon in roster.values()):raise
        # An empty position is encoded as a fainted dummy in a forecast. It cannot exert Pressure.
        log=continuation.ROOT/"runs/sketch5-mb-pair-ppo/empty-targets.log"
        with log.open("a") as out:out.write(f"{os.getpid()} {view.turn} {target_str}\n")
        return None

def parse_frame(view, frame, flip):
    with patch.object(DoubleBattle,"_get_target_mon",target):
        req=frame["request"]
        mons=req["side"]["pokemon"] if req else []
        # Switching can move the simulator's original empty slot onto the bench.
        if not any(m["condition"]=="0 fnt" and m["ident"].endswith(": Magikarp") for m in mons[2:]):
            return original_frame(view,frame,flip)
        lines,req=continuation.remap(frame["events"],req,flip)
        continuation.events(view,lines)
        roster=req["side"]["pokemon"]
        slots={}
        for i,m in enumerate(roster):
            role,name=m["ident"].split(": ",1)
            name=continuation.known_name(view,role,name)
            m["ident"]=f"{role}: {name}"
            slots[name]=i+1
            if m["ident"] in view.team:continue
            if not (name=="Magikarp" and m["condition"]=="0 fnt"):
                raise ValueError(f"Unknown forecast roster entry {m['ident']}")
            used={x["ident"] for x in roster}
            fainted=view._active_pokemon.get(role+"ab"[i]) if i<2 else None
            if fainted is None or not fainted.fainted or f"{role}: {fainted.name}" in used:
                fainted=next((p for ident,p in view.team.items() if p.fainted and ident not in used),None)
            if fainted is None:
                raise UnknownDummy("no public fainted identity for bench placeholder")
            m.update(ident=f"{role}: {fainted.name}",details=fainted._last_details,moves=list(fainted.moves))
            slots[fainted.name]=i+1
        view.parse_request(req)
        assert len(view.team)==len(view.opponent_team)==6
        return slots

def forecast(service,pos,orders,beliefs,depth):
    try:
        return original_forecast(service,pos,orders,beliefs,depth)
    except (ValueError,UnknownDummy) as exc:
        # An invented Magikarp can also appear as the acting Pokémon in a forecast.
        # No observed identity gives the BC model a well-defined reply. Use the
        # archived planner's own no-worlds fallback for this search decision only.
        if not isinstance(exc,UnknownDummy) and not re.search(r"cannot add p[12]: Magikarp to",str(exc)):
            raise
        log=continuation.ROOT/"runs/sketch5-mb-pair-ppo/unscorable-forecasts.log"
        with log.open("a") as out:out.write(f"{sys.argv[0]} {os.getpid()} {pos.get('turn')} {exc}\n")
        # The Node process has pending branches. Start its next search from a clean state.
        atexit.unregister(service.close)
        service.close()
        service.proc.stdin.close()
        service.proc.stdout.close()
        Hybrid.__init__(service)
        return []

def install():
    continuation.parse_frame=parse_frame
    Hybrid.forecast=forecast

