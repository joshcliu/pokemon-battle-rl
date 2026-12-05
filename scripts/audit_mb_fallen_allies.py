"""Check no-exposure parity and reproduce the first improved and worsened KO-state replays."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import eval_mb_fallen_allies as ev

s,data,league,study=ev.s,ev.data,ev.league,ev.study
OUT=ev.OUT


def exposure(r):
    sheets="\n".join((data.ROOT/r[k]).read_text().lower() for k in ("own","foe"))
    return "last respects" in sheets or "supreme overlord" in sheets


def run(r,arm,override=None):
    m=data.Match();league.league_opponent(m,r["op"],r["own"],r["foe"])
    ref=study.policy(r["seed"],arm,r["own"],r["foe"],{})
    m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
    torch.manual_seed(r["sim"]+700000000)
    steps=[]
    for i in range(600):
        view=m.view;obs=m.obs()
        a=ref(m,view,data.batch_obs(obs))
        if override is not None and i==override["step"]:
            assert data.old.digest(obs)==override["digest"]
            a=override["action"]
        steps.append(dict(step=i,turn=m.battle.turn,digest=data.old.digest(obs),action=np.asarray(a).tolist(),
            order=league.text_choice(view,a).removeprefix("/choose "),
            fallen=[sum(p.fainted for p in v.values()) for v in (view.team,view.opponent_team)],
            active=[None if p is None else p.name for p in (*view.active_pokemon,*view.opponent_active_pokemon)]))
        done,reward=m.step(a)
        if done:break
    assert done
    digest=hashlib.sha256(json.dumps(m.battle.input_log[2:],sort_keys=True,separators=(",",":")).encode()).hexdigest()
    return (1+reward)/2,digest,steps


def main():
    sel=data.read(OUT/"selection.json")
    rows=sel["fixtures"]
    raw=[]
    clear=[r for r in rows if not exposure(r)]
    parity=[sum(r["digests"][j]==r["digests"][0] for r in clear) for j in range(4)]
    notes=[]
    for sign in (1,-1):
        chosen=next((r for r in rows if (r["scores"][3]-r["scores"][0])*sign>0),None)
        if chosen is None:continue
        r=chosen
        score0,hash0,t0=run(r,study.BASE)
        score1,hash1,t1=run(r,study.BOTH)
        assert (score0,score1)==(r["scores"][0],r["scores"][3]) and (hash0,hash1)==(r["digests"][0],r["digests"][3])
        a,b=next((a,b) for a,b in zip(t0,t1) if a["action"]!=b["action"])
        assert a["digest"]==b["digest"] and a["step"]==b["step"]
        intervention,_,_=run(r,study.BASE,b)
        raw.append(dict(fixture={k:r[k] for k in ("own","foe","seed","op","sim","seat","lineup","opp_lineup")},
                        original=a,corrected=b,score=[score0,intervention,score1],digests=[hash0,hash1]))
        notes.append(f"| {Path(r['own']).stem} / {Path(r['foe']).stem} | {r['op']}, turn {a['turn']} | {a['fallen']} | {a['order']} | {b['order']} | {score0:g} / {intervention:g} / {score1:g} |")
    md=["# Where did knockout history change play?","",
        f"Of 128 complete games, {len(clear)} involved sheets with neither Last Respects nor Supreme Overlord. On these fixtures the native-state, ranking and combined variants reproduced the original complete transcript on {parity[1]}, {parity[2]} and {parity[3]} games, respectively. This sheet-level check includes unselected reserves because the planner samples unseen opposing reserves.","",
        "The examples use the earliest improved and earliest worsened full-game fixture for the combined correction. The middle result follows only the first different joint move, then returns to the original policy. All full transcripts were reproduced.","",
        "| Our team / opponent | Opponent and turn | Fallen allies / enemies | Original joint order | Corrected joint order | Original / one-turn intervention / corrected |","|---|---|---|---|---|---:|",*notes,
        "","[Exact source positions](replays.json) · [Full factorial](README.md)"]
    league.write_locked(OUT/"replays.json",dict(no_exposure=len(clear),identical=parity,examples=raw))
    (OUT/"replays.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":data.init();main()

