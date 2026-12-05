"""Use the original battle transformer in four equivalent active-slot coordinate systems."""
import argparse
from copy import copy
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from poke_env.environment import DoublesEnv

import mb_competitive_final_ppo as s
from vgc_posttrain import players

data,league,original=s.data,s.league,s.original
BASE=s.PARENT
OUTSIDE,ALL="symmetricoutsideppo","symmetricbattleppo"
ARMS=(BASE,OUTSIDE,ALL)
NAME="sketch5-mb-slot-symmetric-ppo"
RUN,OUT=data.ROOT/"runs"/NAME,data.ROOT/"results"/NAME
NATIVE=s.actor.ctx.parent.ARCHIVED_DISTRIBUTION
TRANSFORMS=((False,False),(True,False),(False,True),(True,True))


def mirrored_view(source,ally,foe):
    v=copy(source)
    for flip,role,field in ((ally,source.player_role,"_active_pokemon"),(foe,source.opponent_role,"_opponent_active_pokemon")):
        if flip:
            old=getattr(source,field)
            setattr(v,field,{role+new:old[role+prev] for new,prev in (("a","b"),("b","a")) if role+prev in old})
    if ally:
        for field in ("_can_mega_evolve","_can_z_move","_can_dynamax","_can_tera","_available_moves","_available_switches","_force_switch","_trapped"):
            setattr(v,field,getattr(source,field)[::-1])
    return v


@lru_cache(maxsize=4)
def action_map(ally,foe):
    a=torch.arange(107)
    for i in range(7,107):
        loc=(i-7)%5-2
        if ally and loc in (-2,-1):a[i]=i+(-3-loc)-loc
        if foe and loc in (1,2):a[i]=i+(3-loc)-loc
    assert torch.equal(a[a],torch.arange(107))
    return a


def map_pairs(pairs,ally,foe):
    mapped=action_map(ally,foe)[pairs]
    return mapped[:,[1,0]] if ally else mapped


def transformed(view,raw,ally,foe):
    if not ally and not foe:
        return raw
    encoded=players()[0].embed_battle(mirrored_view(view,ally,foe),fake_rating=2000)
    mask=raw["action_mask"].reshape(1,2,107)
    if ally:mask=mask[:,[1,0]]
    return dict(observation=torch.from_numpy(encoded)[None],action_mask=mask[:,:,action_map(ally,foe)].reshape(1,214))


def indices(pairs):
    return pairs[:,0]*107+pairs[:,1]


@torch.no_grad()
def ensemble(model,raw,view,seed,native,need_core,audit):
    pairs,old=native(model,raw)
    phi=s.ei.mechanics(view,pairs)
    mechanics=torch.from_numpy(phi.astype(np.float32))[None]
    ctx=s.actor.ctx
    initial=ctx.trained(seed) if need_core else None
    proposer=s.actor.frozen(seed,original.fit.TARGET,s.actor.UPDATES)
    refppo=original.study.ppo.exact_scores(seed,raw,view,True)
    assert torch.equal(refppo[0],pairs)
    core=[]
    outside=[]
    for a,b in TRANSFORMS:
        ob=transformed(view,raw,a,b)
        legal,lp=NATIVE(model,ob)
        mapped=map_pairs(pairs,a,b)
        codes=indices(legal)
        if len(codes)!=len(mapped) or not torch.equal(codes.sort().values,indices(mapped).sort().values):
            audit["non_bijective"]=audit.get("non_bijective",0)+1
            return None
        lookup=torch.empty(107*107,dtype=torch.long)
        lookup[codes]=torch.arange(len(codes))
        base=lp[lookup[indices(mapped)]]
        assert torch.equal(map_pairs(mapped,a,b),pairs)
        def scores(head,ex):
            z=head(ctx.contextual(ex,ob["observation"]),ob["observation"],mapped[None],mechanics,ex)[0]
            return (base+ctx.BETA*z).log_softmax(0)
        if need_core:
            value=scores(*initial)
            core.append(value)
            if not (a or b):torch.testing.assert_close(value,old,rtol=1e-5,atol=2e-5)
        val=scores(proposer.head,proposer.encoder)
        outside.append(val)
        if not (a or b):
            np.testing.assert_allclose(val.numpy()+phi@s.ei.fitted(seed),refppo[1],atol=2e-5,rtol=1e-5)
    def mean(views):
        return torch.stack(views).logsumexp(0)-np.log(len(views))
    lp=mean(core) if need_core else old
    combined=mean(outside)
    for arr in (lp,combined):torch.testing.assert_close(arr.exp().sum(),torch.tensor(1.),atol=2e-5,rtol=0)
    return dict(pairs=pairs,lp=lp,old=old,phi=phi,proposals=combined.numpy()+phi@s.ei.fitted(seed),native_outside=refppo[1])


def policy(seed,arm,own,foe,audit):
    ref=original.policy(seed,BASE,own,foe,audit)
    if arm==BASE:
        return ref
    @torch.no_grad()
    def play(match,view,raw):
        def run(*args):
            model,ob,v,sd,prior,beta=args[:6]
            if any(v.force_switch) or not all(m and not m.fainted for m in [*v.active_pokemon,*v.opponent_active_pokemon]):
                return s.CUSTOM(*args)
            native=s.ei.distribution
            enc=ensemble(model,ob,v,sd,native,arm==ALL,audit)
            if enc is None:
                return s.CUSTOM(*args)
            p,base=enc["pairs"],enc["lp"]
            def distribution(m,x):
                return p,base
            def outside(sd,x,view,new):
                assert new
                return p,enc["proposals"]
            with patch.object(s.ei,"distribution",distribution),patch.object(s.old.ppo,"exact_scores",outside):
                r=s.CUSTOM(*args)
            if r["ids"] is None:
                native_scores=enc["old"].numpy()+enc["phi"]@s.ei.fitted(sd)
                return dict(r,action=p[native_scores.argsort()[::-1][0]].tolist())
            audit["eligible"]=audit.get("eligible",0)+1
            if audit.get("audit_candidates"):
                native_res=s.CUSTOM(*args)
                assert native_res["ids"] is not None
                audit["changed_proposals"]=audit.get("changed_proposals",0)+int(set(native_res["ids"])!=set(r["ids"]))
                audit["changed_choice"]=audit.get("changed_choice",0)+int(native_res["action"]!=r["action"])
            return r
        with patch.object(original,"custom",run):
            return ref(match,view,raw)
    return play


def check(r):
    dest=RUN/"check"/f"{r['index']}.json"
    if dest.exists():return
    b=data.load_gzip(s.rootfile(r["index"]))["kept"]["uniform"]
    m=data.Match(independent=True)
    try:
        league.league_opponent(m,r["op"],r["own"],r["foe"])
        m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
        for step in b["prefix"]:m.battle.step(step["choices"])
        assert data.old.digest(m.obs())==b["digest"]
        before=m.obs()
        # The mirrored public observation built by the native feature encoder must
        # exchange the active identity flags and preserve each physical roster slot.
        for a,h in TRANSFORMS:
            encoded=transformed(m.view,data.batch_obs(before),a,h)
            native_mask=DoublesEnv.get_action_mask(mirrored_view(m.view,a,h))
            np.testing.assert_array_equal(encoded["action_mask"][0].numpy(),native_mask)
            x=encoded["observation"].reshape(12,-1)
            src=torch.as_tensor(before["observation"]).reshape(12,-1)
            for j,flip in ((0,a),(6,h)):
                flags=src[j:j+6,-9:-7]
                torch.testing.assert_close(x[j:j+6,-9:-7],flags.flip(-1) if flip else flags)
            torch.testing.assert_close(x[:,-7:],src[:,-7:])
        results={}
        for arm in ARMS[1:]:
            audit={"audit_candidates":True}
            a=policy(r["seed"],arm,r["own"],r["foe"],audit)(m,m.view,data.batch_obs(before))
            results[arm]=dict(action=a,audit=audit)
            assert np.array_equal(before["observation"],m.obs()["observation"])
        league.write_locked(dest,dict(index=r["index"],seed=r["seed"],digest=b["digest"],results=results))
    finally:
        m.battle.close()


def main(jobs):
    refs=[Path(__file__),OUT/"protocol.md",s.OUT/"boards.json",s.OUT/"inputs.json",s.old.OUT/"control-lock.json"]
    inputs=dict(matrix=data.read(s.OUT/"inputs.json")["matrix"],hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    dest=OUT/"inputs.json"
    if dest.exists() and data.read(dest)!=inputs:
        previous=data.read(dest)
        assert previous["matrix"]==inputs["matrix"]
        assert all(previous["hashes"][p]==v for p,v in inputs["hashes"].items() if p!=str(Path(__file__).relative_to(data.ROOT)))
        dest=OUT/"native-view-lock.json"
    league.write_locked(dest,inputs)
    rows=[r for r in data.read(s.OUT/"boards.json") if not r["validation"] and r["rep"]<6]
    s.old.exp.pool(check,[r for r in rows if not (RUN/"check"/f"{r['index']}.json").exists()],jobs)
    recs=[data.read(RUN/"check"/f"{r['index']}.json") for r in rows]
    assert all(sum(r["results"][a]["audit"].get("eligible",0) for r in recs)>=12 for a in ARMS[1:])
    league.write_locked(OUT/"identity.json",recs)
    print("fitting-turn symmetry checks",len(recs),[(a,sum(r["results"][a]["audit"].get("changed_proposals",0) for r in recs)) for a in ARMS[1:]],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,default=12)
    a=p.parse_args()
    data.init()
    RUN.mkdir(parents=True,exist_ok=True)
    main(a.jobs)

