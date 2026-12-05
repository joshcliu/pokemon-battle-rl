"""Attribute the trained PPO policy's joint-order changes on the same held-out boards."""
from functools import lru_cache

import numpy as np
import torch

import audit_mb_onpolicy_critic_calibration as validation
import mb_actor_first_joint_ppo as constrained

parent=validation.study
data,league,OUT=parent.data,parent.league,parent.OUT
LABELS=("search","detached","shared","public","transformer","capped","projected")


@lru_cache(maxsize=12)
def model(seed,key):
    if key in ("detached","shared"):return parent.frozen(seed,parent.ARMS[int(key=="shared")],parent.UPDATES)
    return constrained.learned(seed,constrained.CAP if key=="capped" else constrained.PROJECT)


@torch.no_grad()
def score():
    selection=data.read(OUT/"selection.json")
    rows=[]
    for r in selection["fixtures"]:
        pack=data.load_gzip(validation.path(r))
        assert r["digests"][0]==pack["digest"]
        frames=pack["frames"]
        choices=[]
        tv=[]
        for j in range(0,len(frames),32):
            f=frames[j:j+32]
            x=torch.from_numpy(np.stack([v["public"] for v in f]))
            base=torch.from_numpy(np.stack([v["start"] for v in f]))
            shared=model(r["seed"],"shared")
            full=shared(f,True)[0]
            public=shared.public(5*(x-x[:,:1])).squeeze(-1)
            logits=[base,model(r["seed"],"detached")(f,False)[0],full,base+public,full-public,
                    model(r["seed"],"capped")(f,True)[0],model(r["seed"],"projected")(f,True)[0]]
            choices.extend(torch.stack([p.argmax(1) for p in logits],1).tolist())
            probs=[p.softmax(1) for p in logits]
            tv.extend(torch.stack([(.5*(p-probs[2]).abs().sum(1)) for p in probs],1).tolist())
        rows.append(dict(index=r["index"],direction=r["direction"],op=r["op"],seed=r["seed"],own=r["own"],foe=r["foe"],
            lineup=r["lineup"],opp_lineup=r["opp_lineup"],choices=choices,tv=tv,path_equal=r["digests"][1]==r["digests"][2],
            same_outcome=r["scores"][1]==r["scores"][2]))
    x=np.concatenate([np.array(r["choices"],dtype=int).reshape(-1,len(LABELS)) for r in rows])
    shift=np.concatenate([np.array(r["tv"]).reshape(-1,len(LABELS)) for r in rows])
    assert (x[:,0]==0).all()
    counts={}
    md=["# Which part of the learned policy changes the executed joint order?","",
        "All policies score the same three searched alternatives on the fixed slot-averaged player's held-out native trajectories. The public head uses ten search features for each move. The transformer correction comes from fine-tuning the last encoder block and the joint-command head. Both isolated components inherit the initial simulated score.","",
        "| Scoring rule | Different from original search | Different from full shared PPO | Mean probability shift from shared PPO (TV) |","|---|---:|---:|---:|"]
    for i,k in enumerate(LABELS):
        v=dict(boards=len(x),different_search=int((x[:,i]!=x[:,0]).sum()),different_shared=int((x[:,i]!=x[:,2]).sum()),mean_tv=float(shift[:,i].mean()))
        counts[k]=v
        md.append(f"| {k} | {v['different_search']} / {len(x)} | {v['different_shared']} / {len(x)} | {v['mean_tv']:.4f} |")
    same=sum(r["path_equal"] for r in rows)
    wins=sum(r["same_outcome"] for r in rows)
    md+=["",f"Of 128 matched fixtures against common opponents, the two original learners produced identical full transcripts on {same} and the same terminal result on {wins}. An action count on the fixed trajectories measures a change in choices. The independent full-game experiments measure the win effect.","",
         "[All board-level action indices, change magnitudes and native fours](actor-components.json) · [Full PPO results](README.md) · [Value-gradient interventions](../sketch5-mb-actor-first-joint-ppo/README.md)"]
    league.write_locked(OUT/"actor-components.json",dict(counts=counts,same_transcript=same,same_outcome=wins,fixtures=rows))
    (OUT/"actor-components.md").write_text("\n".join(md)+"\n")
    print("\n".join(md[4:15]),flush=True)


if __name__=="__main__":
    data.init()
    score()

