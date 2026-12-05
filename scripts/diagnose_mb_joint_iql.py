"""Test whether the offline critic ranks real alternative joint moves on roster-disjoint boards."""
import argparse
from functools import lru_cache
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import mb_visited_transformer_data as visited
import train_mb_joint_iql as trainer
from vgc_posttrain import batch_obs, players

data=trainer.data


@lru_cache(maxsize=4)
def critics(seed):
    ck=torch.load(data.RUN/"models"/f"critics-{seed}.pt",map_location="cpu",weights_only=True)
    model=nn.ModuleList([trainer.ActionHead(),trainer.ActionHead()])
    model.load_state_dict(ck["target"])
    return model.eval().requires_grad_(False)


@torch.no_grad()
def predict():
    split=data.split()
    rows=[]
    for f in visited.pick_fixtures():
        if not f["validation"]:
            continue
        r=visited.load_root(f["spec"][0])
        assert split[r["own"]]==split[r["foe"]]==1
        own,foe,seat,op,seed,sim,_=visited.probe.data.fixture(r["index"])
        model=data.frozen(seed)
        with patch.object(visited.probe,"RUN",visited.RUN):
            m=visited.probe.branch_match()
        m.opponent=players()[1]
        data.league.league_opponent(m,op,own,foe)
        item={k:r[k] for k in ("index","seed","sim","op","own","foe","seat")}
        for src in visited.PATHS:
            p=r["paths"][src]
            m.reset(own,foe,sim,seat,preview="native")
            for turn in p["prefix"]:
                m.battle.step(turn["choices"])
            assert visited.digest(m.obs())==p["digest"]
            raw=batch_obs(m.obs())
            tokens=[]
            with model.base.pi_features_extractor.pokemon_encoder.register_forward_hook(lambda _m,_x,y:tokens.append(y)):
                all_actions,lp=data.parent.ARCHIVED_DISTRIBUTION(model,raw)
            phi=data.parent.mechanics(m.view,all_actions)
            lp=(lp+torch.as_tensor(phi@data.logged.ei.fitted(seed),dtype=torch.float32)).log_softmax(0)
            positions={tuple(a):i for i,a in enumerate(all_actions.tolist())}
            idx=[positions[tuple(a)] for a in p["actions"]]
            lp=lp[idx]
            actions=all_actions[idx]
            names=data.parent.semantics(m.view,actions)[np.arange(2),actions.numpy()]
            forecast=torch.as_tensor(p["base"]-p["features"][:,-2],dtype=torch.float32)
            features=torch.stack((forecast,lp.clamp(-20,0)/10,torch.ones_like(lp)),1)[None]
            inputs=[tokens[0].half(),data.actor_tokens(raw["observation"]),actions[None],torch.from_numpy(names)[None],features]
            baseline=((lp+40*(forecast-forecast.max()))/data.logged.TEMPERATURE).numpy()
            baseline-=baseline.max()
            np.testing.assert_allclose(baseline,32*(p["base"]-np.max(p["base"])),atol=2e-5)
            keep=int(np.argmax(p["base"]))
            q=torch.minimum(*(fn(*inputs) for fn in critics(seed)))[0].numpy()
            choices={"parent":keep,"critic_greedy":int(q.argmax())}
            for arm in trainer.ARMS:
                pred=trainer.learner(seed,arm)(*inputs)[0].numpy()
                adjusted=trainer.modify(baseline,pred)
                choices[arm]=keep if adjusted[keep]>=adjusted.max()-1e-8 else int(adjusted.argmax())
            item[src]=dict(choices=choices,q=q.tolist(),orders=p["orders"],digest=p["digest"])
        rows.append(item)
    assert len(rows)==40
    data.league.v1.save(data.OUT/"branch-ranks.json",dict(rows=rows))


def report():
    rows=data.read(data.OUT/"branch-ranks.json")["rows"]
    terminal={r["index"]:r for r in data.read(visited.OUT/"data.json")["fixtures"] if r["validation"]}
    weights=data.read(data.league.OUT/"weights.json")["weights"]
    report={}
    for src in visited.PATHS:
        details=[]
        for r in rows:
            b=r[src]
            ref=terminal[r["index"]][src]
            assert b["digest"]==ref["digest"] and b["orders"]==ref["orders"]
            y=np.mean(ref["outcomes"],axis=0)
            q=np.asarray(b["q"])
            c=b["choices"]
            for a,p in c.items():
                assert p in range(len(q))
            metrics={a:y[p]-y[c["parent"]] for a,p in c.items() if a!="parent"}
            metrics["iql_minus_clone"]=y[c["jointiql"]]-y[c["jointclone"]]
            left,right=np.triu_indices(len(y),1)
            eligible=y[left]!=y[right]
            signs=np.sign(q[left]-q[right])*np.sign(y[left]-y[right])
            details.append(dict(op=r["op"],sim=r["sim"],own=r["own"],foe=r["foe"],metrics=metrics,
                         correct_credit=float(((signs[eligible]+1)/2).sum()),comparable=int(eligible.sum()),
                         observed_board_mean=float(y.mean()),predicted_board_mean=float((q.mean()+1)/2)))
        rng=np.random.default_rng(713457)
        summary={}
        for name in details[0]["metrics"]:
            p=0.;rep=np.zeros(20000)
            for op,w in weights.items():
                v=np.array([r["metrics"][name] for r in details if r["op"]==op])
                p+=w*v.mean()
                rep+=w*v[rng.integers(0,len(v),(len(rep),len(v)))].mean(1)
            summary[name]=dict(estimate=float(p),paired_95=np.quantile(rep,[.025,.975]).tolist())
        denom=sum(r["comparable"] for r in details)
        accuracy=sum(r["correct_credit"] for r in details)/denom if denom else None
        report[src]=dict(summary=summary, within_board_strict_comparisons=denom,
                         within_board_critic_pair_accuracy=accuracy,
                         across_board_pearson=float(np.corrcoef([r["observed_board_mean"] for r in details],
                                                                [r["predicted_board_mean"] for r in details])[0,1]),
                         rows=details)
    data.league.v1.save(data.OUT/"branch-validation.json", report)
    print({k:v["summary"] for k,v in report.items()},flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("predict","report"))
    args=ap.parse_args()
    data.logged.base.init()
    predict() if args.stage=="predict" else report()

