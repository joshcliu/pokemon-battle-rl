"""Compare trained joint heads at a common scale and under the same KL and log-odds bounds."""
import functools
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import mb_joint_search_value as calibration
import train_mb_tactical_effects as tac
from vgc_posttrain import Match,batch_obs

NAME="sketch5-mb-joint-policy-trust"
OUT=tac.league.ROOT/"results"/NAME
RUN=tac.league.ROOT/"runs"/NAME
ARMS=("terminal28","trustterminal","trusteffects")
CAP=.05
LOG_ODDS=2.
ORIGINAL=tac.league.battle_policy


def head(arm):
    return "tacticaleffects" if arm=="trusteffects" else "tacticalterminal"


def checkpoint(seed,arm):
    return tac.checkpoint(seed,head(arm))


def bounded(scores,q):
    scores=np.asarray(scores,np.float64)
    q=np.asarray(q,np.float64)
    q=q-np.max(q)
    span=-q.min()
    if span<1e-10:return 0.,0.
    prior=np.exp(scores-scores.max())
    prior/=prior.sum()
    def divergence(scale):
        shift=scale*q
        mass=prior*np.exp(shift)
        z=mass.sum()
        return float((mass@shift)/z-np.log(z))
    high=LOG_ODDS/span
    kl=divergence(high)
    if kl<=CAP:return high,max(0.,kl)
    low=0.
    for _ in range(20):
        mid=(low+high)/2
        if divergence(mid)<=CAP:low=mid
        else:high=mid
    return low,max(0.,divergence(low))


def direct_kl(scores,new_scores):
    def logsoft(x):
        x=x-x.max()
        return x-np.log(np.exp(x).sum())
    a,b=map(logsoft,(np.asarray(scores,np.float64),np.asarray(new_scores,np.float64)))
    return float(np.exp(b)@(b-a))


def policy(seed,own,foe,mode,arm):
    original=ORIGINAL(mode,seed,own,foe,"candidate")
    m,_=tac.trained(seed,head(arm))
    def act(match,view,obs):
        @torch.no_grad()
        def dist(transformer,raw):
            ps,base=tac.ARCHIVED_DISTRIBUTION(transformer,raw)
            if len(ps)<2:return ps,base
            phi=tac.expert.mechanics(view,ps)
            slots,joint=tac.semantic.features(view,ps.numpy(),phi)
            q=tac.correction(m(torch.from_numpy(slots),torch.from_numpy(joint)))
            if arm=="terminal28":scale=28.
            else:scale,_=bounded(base.numpy()+phi@tac.expert.fitted(seed),q.numpy())
            return ps,(base+scale*q).log_softmax(0)
        with patch.object(tac.expert,"distribution",dist):return original(match,view,obs)
    return act


@torch.no_grad()
def main():
    tac.init()
    paths=[Path(__file__),tac.data.OUT/"fit-inputs.json",tac.data.OUT/"selection.json",tac.data.OUT/"verified.json",OUT/"protocol.md"]
    paths.extend(tac.checkpoint(s,arm) for arm in tac.ARMS for s in tac.SEEDS)
    tac.league.write_locked(OUT/"inputs.json",dict(KL=CAP,log_odds=LOG_ODDS,raw_scale=28,
        hashes={str(p.relative_to(tac.league.ROOT)):tac.league.v1.filehash(p) for p in paths}))
    fixtures=[]
    for i,j,panel,source in calibration.cases():
        if panel not in ("val48","val40"):continue
        saved=tac.data.read("context",i)["rows"][j]
        own,foe,seat,op,seed,sim,_=tac.data.context.fixture(i)
        m=Match()
        tac.league.league_opponent(m,op,own,foe)
        m.reset(own,foe,sim,seat,preview="native")
        generator=torch.Generator().manual_seed(sim+1020)
        for _ in range(saved["request"]):
            p,score=tac.expert.prior_scores(tac.expert.policy(seed,2),batch_obs(m.obs()),m.view,seed)
            pick=torch.multinomial(torch.from_numpy(score/1.5).softmax(0),1,generator=generator)
            assert not m.step(p[int(pick)].tolist())[0]
        raw=batch_obs(m.obs())
        np.testing.assert_array_equal(m.obs()["observation"],saved["obs"])
        ps,_=tac.ARCHIVED_DISTRIBUTION(tac.expert.policy(seed,2),raw)
        phi=tac.expert.mechanics(m.view,ps)
        slots,joint=tac.semantic.features(m.view,ps.numpy(),phi)
        measurements=[]
        for s in tac.SEEDS:
            pairs,lp=tac.ARCHIVED_DISTRIBUTION(tac.expert.policy(s,2),raw)
            assert torch.equal(ps,pairs)
            scores=lp.numpy()+phi@tac.expert.fitted(s)
            for arm in tac.ARMS:
                model,original_scale=tac.trained(s,arm)
                q=tac.correction(model(torch.from_numpy(slots),torch.from_numpy(joint))).numpy().astype(np.float64)
                trust,limit=bounded(scores,q)
                for tag,scale in (("tuned",original_scale),("same28",28.),("bounded",trust)):
                    new=scores+scale*q
                    kl=direct_kl(scores,new)
                    if tag=="bounded":
                        assert np.isclose(limit,kl,atol=1e-9) and kl<=CAP+1e-8 and np.ptp(scale*q)<=LOG_ODDS+1e-8
                    measurements.append(dict(seed=s,head=arm,rule=tag,scale=float(scale),kl=kl,
                        changed=bool(new.argmax()!=scores.argmax())))
        fixtures.append(dict(own=Path(own).stem,foe=Path(foe).stem,op=op,seat=seat,sim=sim,
            lineup=m.lineup,opp_lineup=m.opponent.lineup,panel=panel,measurements=measurements))
    assert len(fixtures)==88
    results={}
    for arm in tac.ARMS:
        for tag in ("tuned","same28","bounded"):
            x=[v for r in fixtures for v in r["measurements"] if v["head"]==arm and v["rule"]==tag]
            results[arm+"-"+tag]=dict(mean_kl=float(np.mean([v["kl"] for v in x])),p95_kl=float(np.quantile([v["kl"] for v in x],.95)),
                                      maximum_kl=max(v["kl"] for v in x),changed=sum(v["changed"] for v in x),decisions=len(x))
    tac.league.v1.save(OUT/"trust.json",dict(results=results,fixtures=fixtures))
    print(results,flush=True)


if __name__=="__main__":main()

