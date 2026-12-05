"""Decode two illustrative forecast-transfer cases from the training-only command audit."""
import json
import numpy as np
import torch
from poke_env.environment import DoublesEnv

import measure_mb_continuation_credit as study
from vgc_posttrain import Match,batch_obs


@torch.no_grad()
def describe(r):
    i=r["index"]
    g=study.read(i)
    root=next(x for x in g["rows"] if x["request"]==r["request"])
    own,foe,seat,op,seed,sim,_=study.data.fixture(i)
    match=Match();study.league.league_opponent(match,op,own,foe);match.reset(own,foe,sim,seat,preview="native")
    model=study.expert.policy(seed,2)
    gen=torch.Generator().manual_seed(sim+1020)
    for _ in range(root["request"]):
        ps,scores=study.expert.prior_scores(model,batch_obs(match.obs()),match.view,seed)
        a=torch.multinomial(torch.from_numpy(scores/1.5).softmax(0),1,generator=gen)
        assert not match.step(ps[int(a)].tolist())[0]
    np.testing.assert_array_equal(root["obs"],match.obs()["observation"])
    rows=[]
    for n,pair in enumerate(root["actions"]):
        order=DoublesEnv.action_to_order(pair.astype(np.int64),match.view,strict=True)
        desc=[]
        for slot,individual in enumerate((order.first_order,order.second_order)):
            actor=match.view.active_pokemon[slot]
            choice=individual.order
            tgt=getattr(individual,"move_target",0)
            target=(match.view.opponent_active_pokemon[tgt-1] if tgt>0 else match.view.active_pokemon[-tgt-1] if tgt<0 else None)
            desc.append(dict(actor=getattr(actor,"species",None),choice=getattr(choice,"id",None) or getattr(choice,"species",None) or str(choice),
                             target=getattr(target,"species",None),mega=bool(getattr(individual,"mega",False))))
        rows.append(dict(commands=desc,cheap_wins=sum(x[n] for x in r["cheap"]),deployed_wins=sum(x[n] for x in r["deployed"])))
    return {key:r[key] for key in ("index","own","foe","opponent","turn","seat","sim","seed")}|dict(rows=rows)


def main():
    study.init()
    records=json.loads((study.OUT/"transfer.json").read_text())["records"]
    selected={}
    for r in records:
        cheap=np.mean(r["cheap"],axis=0);deployed=np.asarray(r["deployed"])
        choice=int(cheap.argmax())
        if not choice or cheap[choice]-cheap[0]<.20:continue
        a,b=np.split(deployed,2)
        contrast=[v[:,choice].mean()-v[:,0].mean() for v in (a,b)]
        key="both_halves_favor_same_change" if min(contrast)>0 else "both_halves_favor_original" if max(contrast)<0 else None
        if key is not None and key not in selected:selected[key]=describe(r)
    study.league.v1.save(study.OUT/"examples.json",dict(selection="First case by fixture index per category with cheap gain >= 0.20 against the original and the same strict sign in both halves of the six deployed draws. Illustrations selected after observing outcomes.",examples=selected))
    print(list(selected),flush=True)


if __name__=="__main__":
    main()

