"""Find independently repeated, interpretable examples of partner-dependent commands."""
import gzip
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import mb_tactical_data as data
import train_mb_tactical_effects as tac
from vgc_posttrain import Match,batch_obs


def public_example(example):
    source=example["source"]
    index=example["index"]
    own,foe,seat,op,seed,sim,_=data.SOURCES[source].fixture(index)
    saved=next(r for r in data.read(source,index)["rows"] if r["request"]==example["request"])
    match=Match()
    data.league.league_opponent(match,op,own,foe)
    match.reset(own,foe,sim,seat,preview="native")
    rng=torch.Generator().manual_seed(sim+1020)
    for _ in range(example["request"]):
        p,score=tac.expert.prior_scores(tac.expert.policy(seed,2),batch_obs(match.obs()),match.view,seed)
        i=torch.multinomial(torch.from_numpy(score/1.5).softmax(0),1,generator=rng).item()
        assert not match.step(p[i].tolist())[0]
    np.testing.assert_array_equal(match.obs()["observation"],saved["obs"])
    assert (Path(own).stem,Path(foe).stem,match.battle.turn)==(example["own"],example["foe"],example["turn"])
    def describe(team):
        return [dict(name=p.name,hp=float(p.current_hp_fraction)) if p is not None else None for p in team]
    return dict(own=describe(match.view.active_pokemon),opponent=describe(match.view.opponent_active_pokemon),
                lineup=match.lineup,opposing_lineup=match.opponent.lineup)


@torch.no_grad()
def main():
    tac.init()
    source=json.loads((data.OUT/"data.json").read_text())
    fixtures={ (r["source"],r["index"]):r for r in source["fixtures"] if r["validation"] }
    counts=Counter()
    examples=[]
    for (source_name,index),fixture in fixtures.items():
        with gzip.open(data.path(source_name,index),"rb") as stream:g=pickle.load(stream)
        for r in g["rows"]:
            if r["refined"] is None:continue
            counts["refined_validation_boards"]+=1
            y=r["observed"][:,:,0]
            fresh=r["refined"][:,:,0]
            complete=lambda a:(a[np.isfinite(a).all(1)]+1)/2
            sets=[complete(y),complete(fresh),complete(fresh[:12]),complete(fresh[12:])]
            if any(len(part)==0 for part in sets):continue
            means=[part.mean(0) for part in sets]
            seed=g["seed"]
            base=r["logp"]+r["joint"][:,:16]@tac.expert.fitted(seed)
            predictions={"parent":base}
            for arm in tac.ARMS:
                m,scale=tac.trained(seed,arm)
                adjustment=tac.correction(m(torch.tensor(r["slot"]),torch.tensor(r["joint"]))).numpy()
                predictions[arm]=base+scale*adjustment
            for slot,ix in (("left",[0,1,2,3]),("right",[0,2,1,3])):
                def conditional(q):
                    a,b,c,d=q[ix]
                    return np.array([b-a,d-c])
                diffs=np.stack([conditional(m) for m in means])
                signs=np.sign(diffs)
                if signs[0]@signs[1]!=2 or signs[0,0]*signs[0,1]>=0:continue
                counts["replicated_slot_reversals"]+=1
                two_halves=bool((signs[2:]==signs[0]).all())
                counts["also_repeated_in_both_fresh_halves"]+=int(two_halves)
                correct={k:bool((np.sign(conditional(v))==signs[1]).all()) for k,v in predictions.items()}
                for k,v in correct.items():counts[k+"_correct"]+=int(v)
                row={k:g[k] for k in ("own","foe","seat","sim","seed","op")}
                row.update(source=source_name,index=index,request=r["request"],turn=r["turn"],slot=slot,
                    initial_orders=r["selected_orders"],columns=list(ix),valid_draws=[len(v) for v in sets],
                    archived_win_score=means[0].tolist(),independent_win_score=means[1].tolist(),
                    heldout_by_half=[m.tolist() for m in means[2:]],conditional_gain=diffs.tolist(),
                    correct_rankings=correct,both_halves=two_halves,
                    support=float(np.abs(diffs[[0,2,3]]).min()),full_policy_terminal=r["deployed"].tolist() if r["deployed"] is not None else None)
                examples.append(row)
    examples.sort(key=lambda r:(-r["both_halves"],-r["support"],r["source"],r["index"],r["request"],r["slot"]))
    result=dict(split="validation rosters, only from boards selected by an archived reversal",counts=dict(counts),
                selection="both fresh halves repeat the reversal, then largest minimum effect across archived draws and both fresh halves",
                strongest=examples[:3],
                learned=[r for r in examples if r["correct_rankings"]["tacticaleffects"] and not r["correct_rankings"]["parent"]][:3])
    for row in result["strongest"]+result["learned"]:
        if "board" not in row:row["board"]=public_example(row)
    data.league.v1.save(data.OUT/"examples.json",result)
    print(dict(counts),flush=True)


if __name__=="__main__":main()

