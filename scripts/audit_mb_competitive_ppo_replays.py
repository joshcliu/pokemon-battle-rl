"""Restore matched wins and losses and intervene once at the first changed joint command."""
import hashlib
import json
from pathlib import Path

import torch

import eval_mb_competitive_final_ppo as direct
import eval_mb_slot_symmetric_ppo as mirror

data,league=direct.data,direct.league


@torch.no_grad()
def game(module,row,arm,change=None):
    choose=(direct.policy if module is direct else mirror.s.policy)(row["seed"],arm,row["own"],row["foe"],{})
    m=data.Match()
    league.league_opponent(m,row["op"],row["own"],row["foe"])
    m.reset(row["own"],row["foe"],row["sim"],row["seat"],preview="native")
    torch.manual_seed(row["sim"]+700000000)
    assert (m.lineup,m.opponent.lineup)==(row["lineup"],row["opp_lineup"])
    steps=[]
    for i in range(600):
        obs=m.obs()
        state=data.old.digest(obs)
        action=choose(m,m.view,data.batch_obs(obs))
        if change and i==change["request"]:
            assert state==change["state"]
            action=change["action"]
        side=lambda mons:[dict(name=p.name,hp=round(p.current_hp_fraction,3)) if p else None for p in mons]
        steps.append(dict(request=i,turn=m.battle.turn,state=state,action=action,order=league.text_choice(m.view,action),
                          own=side(m.view.active_pokemon),foe=side(m.view.opponent_active_pokemon)))
        done,reward=m.step(action)
        if done:break
    assert done
    h=hashlib.sha256(json.dumps(m.battle.input_log[2:],sort_keys=True,separators=(",",":")).encode()).hexdigest()
    return steps,(1+reward)/2,h


def main():
    results=[]
    for module,base in ((direct,direct.s.PARENT),(mirror,mirror.s.BASE)):
        sel=data.read(module.OUT/"selection.json")
        candidates=list(module.ARMS[1:])
        choice=max(candidates,key=lambda a:sel["scores"][a])
        j=module.ARMS.index(choice)
        for direction in (1,-1):
            matches=[r for r in sel["fixtures"] if r["op"] in direct.s.CHAMPIONS and direction*(r["scores"][j]-r["scores"][0])>0]
            if not matches:continue
            r=min(matches,key=lambda c:(c["index"],c["direction"]))
            old,old_score,old_id=game(module,r,base)
            new,new_score,new_id=game(module,r,choice)
            assert (old_id,new_id)==(r["digests"][0],r["digests"][j]) and (old_score,new_score)==(r["scores"][0],r["scores"][j])
            idx=next(k for k,(x,y) in enumerate(zip(old,new)) if x["action"]!=y["action"])
            assert all(x["state"]==y["state"] for x,y in zip(old[:idx+1],new[:idx+1],strict=True))
            _,single,single_id=game(module,r,base,new[idx])
            results.append(dict(arm=choice,seed=r["seed"],op=r["op"],own=Path(r["own"]).stem,foe=Path(r["foe"]).stem,
                lineup=r["lineup"],opp_lineup=r["opp_lineup"],seat=r["seat"],sim=r["sim"],original=old[idx],updated=new[idx],
                outcomes=[old_score,single,new_score],digests=[old_id,single_id,new_id]))
    dest=direct.OUT
    league.write_locked(dest/"matched-replays.json",results)
    md=["# What changed in wins and losses against the search champions?","",
        "For each policy family, take the first champion fixture in stored order that it improved and the first that it worsened. Both complete battle transcripts reproduced exactly. A third run plays only the first changed joint order and then returns control to the incumbent. All three start with the same lineups, seat and game randomness.","",
        "| Policy | Our team vs foe | Seed, opponent, turn | Incumbent order | Challenger order | Incumbent / one changed turn / challenger |",
        "|---|---|---|---|---|---|"]
    for r in results:
        show=lambda z:z.removeprefix("/choose ").replace("|"," / ")
        scores=" / ".join("win" if v==1 else "loss" if v==0 else "draw" for v in r["outcomes"])
        md.append(f"| {r['arm']} | {r['own']} vs {r['foe']} | {r['seed']}, {r['op']}, {r['updated']['turn']} | {show(r['original']['order'])} | {show(r['updated']['order'])} | {scores} |")
    md+=["","These are selected examples at individual random seeds. Returning to the incumbent tests the intervention within that particular continuation. The five-opponent win-rate comparisons use every fixture.","","[Board HP, native fours, commands, replay hashes and simulator seeds](matched-replays.json) · [Exact selection team matrix](team-matrix.md)"]
    (dest/"matched-replays.md").write_text("\n".join(md)+"\n")
    print("\n".join(md[:11]),flush=True)


if __name__=="__main__":
    data.init()
    main()

