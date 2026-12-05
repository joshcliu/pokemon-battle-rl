"""Reproduce paired full-game flips and identify the first changed command."""
import hashlib
import json
from pathlib import Path

import torch

import eval_mb_roster_order_forecast as ev

study, data, league=ev.study,ev.data,ev.league


def active(mons):
    return [None if m is None else dict(name=m.name,hp=round(float(m.current_hp_fraction),3)) for m in mons]


@torch.no_grad()
def trajectory(r,new):
    seed,own,foe=r["seed"],r["own"],r["foe"]
    actor=(ev.policy(seed,ev.ARM,own,foe,{}) if new else study.inc.policy(seed,own,foe,"modalreply"))
    match=data.Match()
    league.league_opponent(match,r["op"],own,foe)
    match.reset(own,foe,r["sim"],r["seat"],preview="native")
    torch.manual_seed(r["sim"]+700000000)
    rows=[]
    while True:
        view=match.view
        a=actor(match,view,data.batch_obs(match.obs()))
        row=dict(turn=match.battle.turn,active=active(view.active_pokemon),opposing=active(view.opponent_active_pokemon),
                 order=league.text_choice(view,a).removeprefix("/choose "))
        i=len(match.battle.input_log)
        done,reward=match.step(a)
        row["inputs"]=match.battle.input_log[i:]
        rows.append(row)
        if done:break
    digest=hashlib.sha256(json.dumps(match.battle.input_log[2:],sort_keys=True,separators=(",",":")).encode()).hexdigest()
    assert digest==r["digests"][int(new)] and (1+reward)/2==r["scores"][int(new)]
    assert (match.lineup,match.opponent.lineup)==(r["lineup"],r["opp_lineup"])
    return rows


def trace(r):
    base=trajectory(r,False);new=trajectory(r,True)
    for n,(a,b) in enumerate(zip(base,new)):
        assert all(a[k]==b[k] for k in ("turn","active","opposing"))
        if a["order"]!=b["order"]:
            return dict(fixture=r,request=n,turn=a["turn"],active=a["active"],opposing=a["opposing"],
                        baseline=a["order"],challenger=b["order"],paired_inputs=[a["inputs"][0],b["inputs"][0]],
                        requests=[len(base),len(new)],transcripts=[base,new])
        assert a["inputs"]==b["inputs"]
    raise AssertionError("Outcomes differ without a first differing order")


if __name__=="__main__":
    data.init()
    rows=data.read(ev.OUT/"selection.json")["fixtures"]
    chosen=[]
    for higher in (True,False):
        candidates=[r for r in rows if r["scores"][0]!=r["scores"][1] and (r["scores"][1]>r["scores"][0])==higher]
        if candidates:chosen.append(candidates[0])
    archived=ev.OUT/"replay-examples.json"
    examples=data.read(archived) if archived.exists() else [trace(r) for r in chosen]
    assert [e["fixture"] for e in examples]==chosen
    league.write_locked(ev.OUT/"replay-examples.json",examples)
    md=["# Where the two forecasts first changed our play","",
        "These are the first improved and first worsened full-game outcomes in the locked fixture order, when available. Both policies replayed their archived battle transcripts exactly. The full-game effect includes later play.",""]
    for x in examples:
        r=x["fixture"]
        def label(team):
            return " and ".join("empty slot" if m is None else f"{m['name']} ({m['hp']:.1%} HP)" for m in team)
        md += [f"## {Path(r['own']).stem} against {Path(r['foe']).stem}", "",
               f"Checkpoint {r['seed']} faced {r['op']} from {r['seat']} on simulator seed {r['sim']}. Its native four was {r['lineup']}, against {r['opp_lineup']}. The terminal score went from {r['scores'][0]:g} to {r['scores'][1]:g}.", "",
               f"On turn {x['turn']}, {label(x['active'])} faced {label(x['opposing'])}. The original forecast led to `{x['baseline']}`. Averaging public roster encodings led to `{x['challenger']}`.", ""]
    md += ["[Full paired transcripts](replay-examples.json) · [Exact teams and complete results](selection.json)"]
    (ev.OUT/"replay-examples.md").write_text("\n".join(md)+"\n")

