"""Identify a concrete repeatable interaction from the prespecified validation split."""
from unittest.mock import patch

import numpy as np

import mb_visited_transformer_data as data
from analyze_mb_joint_identifiability import design
from vgc_posttrain import players


def board_state(root,src):
    i=root["index"]
    own,foe,seat,op,_,sim,_=data.probe.data.fixture(i)
    with patch.object(data.probe,"RUN",data.RUN):
        match=data.probe.branch_match()
    match.opponent=players()[1]
    data.league.league_opponent(match,op,own,foe)
    match.reset(own,foe,sim,seat,preview="native")
    for step in root["paths"][src]["prefix"]:
        match.battle.step(step["choices"])
    view=match.view
    assert data.digest(match.obs())==root["paths"][src]["digest"]
    def info(p):
        return dict(species=p.species,hp_fraction=p.current_hp_fraction) if p else None
    return dict(own=[info(p) for p in view.active_pokemon],opposing=[info(p) for p in view.opponent_active_pokemon],
                turn=match.battle.turn,weather=[str(w) for w in view.weather],fields=[str(f) for f in view.fields])


def main():
    data.probe.init()
    rows=sorted((r for r in data.read(data.OUT/"data.json")["fixtures"] if r["validation"]),key=lambda r:r["sim"])
    examples=[]
    stable=positions=0
    simple=opportunities=0
    for r in rows:
        src="searched"
        root=data.load_root(r["index"])
        p=root["paths"][src]
        term=np.array(r[src]["outcomes"])
        y,z=term[:2].mean(0),term[2:].mean(0)
        keep=np.argmax(p["base"])
        alt=np.argsort(-p["base"],kind="stable")
        alt=int(alt[y[alt].argmax()])
        opportunities+=int(y[alt]>y[keep] and z[alt]>z[keep])
        square=False
        _,_,rects=design(p["actions"])
        for rect in rects:
            a,b=y[rect].reshape(2,2),z[rect].reshape(2,2)
            for slot,(left,right) in enumerate(((a[0]-a[1],b[0]-b[1]),(a[:,0]-a[:,1],b[:,0]-b[:,1]))):
                if left[0]*left[1]>=0 or not (left*right>0).all():
                    continue
                stable+=1
                square=True
                if any(ex["kind"]=="replicated_reversal" for ex in examples):
                    continue
                examples.append(dict(kind="replicated_reversal",index=r["index"],sim=r["sim"],teams=[r["own"],r["foe"]],
                              op=r["op"],seed=r["seed"],state=board_state(root,src),own_slot_with_reversal=slot,
                              four_orders=[p["orders"][i] for i in rect],outcomes_draws_by_orders=term[:,rect].tolist()))
        positions+=int(square)
        if alt!=keep and y[alt]>y[keep] and z[alt]>z[keep] and simple<1:
            examples.append(dict(kind="replicated_teacher_choice",index=r["index"],sim=r["sim"],teams=[r["own"],r["foe"]],
                         op=r["op"],seed=r["seed"],state=board_state(root,src),parent=p["orders"][keep],teacher=p["orders"][alt],
                         outcomes_parent_then_teacher=term[:,[keep,alt]].tolist()))
            simple+=1
    out=dict(positions=len(rows),paired_half_draws=[[0,1],[2,3]],replicated_reversal_slot_rectangles=stable,
             positions_with_replicated_reversal=positions,positions_with_replicated_teacher_gain=opportunities,
             selection="Illustrative first qualifying example by simulator seed on the 40 searched validation boards",examples=examples)
    data.league.v1.save(data.OUT/"examples.json",out)
    print(out,flush=True)


if __name__=="__main__":
    main()

