"""Infer the native preview picker's back pair from public leads and synthetic open sheets."""
import argparse
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import tempfile

import numpy as np
import torch
from poke_env.data import to_id_str
from poke_env.environment import DoublesEnv
from poke_env.teambuilder import Teambuilder

import mb_competitive_final_ppo as parent
import mb_opponent_belief as belief
from pokemon_rl.vgcbench import ZIP
from vgc_posttrain import Match, players, team_text

data,league=parent.data,parent.league
NAME="sketch5-mb-hidden-reserve-belief"
OUT,RUN=data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
ARM="conditionalreservebelief"
MIX=(0.,.25,.5,.75,1.)
COMBOS=tuple(combinations(range(6),2))
ORIGINAL=belief.possible_bench


def key(names):
    return "|".join(sorted(names))


@torch.no_grad()
def distributions(view):
    player=players()[0]
    mons=list(view.team.values())
    labels=[to_id_str(m.species) for m in mons]
    assert len(set(labels))==6
    for swaps in view.available_switches:
        swaps[:]=mons
    observations=[]
    masks=[]
    for selected in ((),*COMBOS):
        for i,m in enumerate(mons):
            m._selected_in_teampreview=i in selected
        observations.append(player.embed_battle(view,fake_rating=2000))
        masks.append(DoublesEnv.get_action_mask(view))
    for m in mons:m._selected_in_teampreview=False
    ob=torch.as_tensor(np.stack(observations))
    mask=torch.as_tensor(np.stack(masks))
    logits,_=player.policy.get_logits(dict(observation=ob,action_mask=mask),actor_grad=False)
    first=player.policy.get_dist_from_logits(logits,mask).distribution[0].probs.double()
    probs=np.zeros((len(ob),6,6))
    for i in range(6):
        choice=torch.full((len(ob),1),i+1,dtype=torch.long)
        second=player.policy.get_dist_from_logits(logits,mask,choice).distribution[1].probs.double()
        probs[:,i,:]=(first[:,[i+1]]*second[:,1:7]).numpy()
    np.testing.assert_allclose(probs.sum(axis=(1,2)),1.,rtol=0,atol=4e-6)
    assert np.all(np.diagonal(probs,axis1=1,axis2=2)==0)
    joint={}
    for k,(i,j) in enumerate(COMBOS,1):
        leads=key((labels[i],labels[j]))
        assert (probs[k,[i,j],:]==0).all() and (probs[k,:,[i,j]]==0).all()
        joint[leads]={key((labels[a],labels[b])):float((probs[0,i,j]+probs[0,j,i])*(probs[k,a,b]+probs[k,b,a]))
                    for a,b in combinations([z for z in range(6) if z not in (i,j)],2)}
    return joint


def synthetic(public,profile,rotation):
    entries=[]
    members=tuple(public)
    for species,ability,item,moves in (*members[rotation:],*members[:rotation]):
        spread=profile[to_id_str(species)]
        evs=" / ".join(f"{val} {name}" for stat,name in zip(belief.STATS,("HP","Atk","Def","SpA","SpD","Spe")) if (val:=spread["evs"][stat]))
        lines=[species+(" @ "+item if item!="unknown_item" else ""), "Ability: "+ability,"Level: 50"]
        if evs:lines.append("EVs: "+evs)
        lines.extend([spread["nature"]+" Nature",*["- "+move for move in moves]])
        entries.append("\n".join(lines))
    return "\n\n".join(entries)+"\n"


def table(own,public,prior):
    dest=RUN/"tables"/(prior["key"]+".json")
    if dest.exists():
        return data.read(dest)
    total={}
    ghost=Match(independent=True)
    # The synthetic matches have their own preview callbacks. Preserve the live opponent's generator.
    generator=ghost.opponent.generator
    state=generator.get_state()
    try:
        with torch.random.fork_rng(devices=[]), tempfile.TemporaryDirectory(dir=RUN) as temp:
            for i,profile in enumerate(prior["profiles"]):
                for rot in (0,2,4):
                    sheet=Path(temp)/f"synthetic-{i}-{rot}.txt"
                    sheet.write_text(synthetic(public,profile,rot))
                    def record(view):
                        for lead,values in distributions(view).items():
                            sums=total.setdefault(lead,{})
                            for pair,prob in values.items():
                                sums[pair]=sums.get(pair,0.)+prob
                        return "1234"
                    ghost.reset(str(sheet),own,782000+17*i+rot,"p1",preview_picker=record)
    finally:
        generator.set_state(state)
        ghost.battle.close()
    probs={lead:{k:float(x/sum(v.values())) for k,x in v.items()} for lead,v in total.items()}
    assert len(probs)==15 and all(len(v)==6 and min(v.values())>=0 for v in probs.values())
    result=dict(key=prior["key"],posterior=probs)
    league.write_locked(dest,result)
    return result


def capture(row):
    dest=RUN/"labeled"/f"{row['index']}.json"
    if dest.exists():return
    public,prior=parent.ei.public_info(row["own"],row["foe"],row["seed"])
    predictor=table(row["own"],public,prior)
    # Private labels enter after the prediction has been durably written.
    replay=Match(independent=True)
    try:
        league.league_opponent(replay,row["op"],row["own"],row["foe"])
        replay.reset(row["own"],row["foe"],row["sim"],row["seat"],preview="native")
        assert (replay.lineup,replay.opponent.lineup)==(row["lineup"],row["opp_lineup"])
        leads=[belief.index_name(m,prior["profiles"][0]) for m in replay.view.opponent_active_pokemon]
        selected={belief.index_name(m,prior["profiles"][0]) for m in replay.battle.players[replay.foe].team.values() if m.selected_in_teampreview}
        assert len(leads)==2 and len(selected)==4 and set(leads)<=selected
        real=leads+sorted(selected-set(leads))
    finally:
        replay.battle.close()
    lead=key(real[:2])
    choices=sorted(predictor["posterior"][lead])
    original=[]
    late=[]
    for k in choices:
        four=set(real[:2]+k.split("|"))
        count=sum(set(line)==four for line in prior["lineups"])
        lcount=sum(set(line)==four and key(line[:2])==lead for line in prior["lineups"])
        original.append(1+count+2*lcount)
        late.append(1+count)
    for v in (original,late):
        n=sum(v)
        v[:]=[p/n for p in v]
    d=dict(index=row["index"],own=row["own"],foe=row["foe"],seed=row["seed"],op=row["op"],validation=row["validation"],
           lead=lead,truth=key(real[2:]),choices=choices,original=original,late=late,conditional=[predictor["posterior"][lead][k] for k in choices])
    assert d["truth"] in choices
    league.write_locked(dest,d)


def summarize():
    rows=[data.read(RUN/"labeled"/f"{r['index']}.json") for r in data.read(parent.OUT/"boards.json")]
    def metrics(r,m):
        old=np.array(r["original"])
        p=(1-m)*old+m*np.array(r["conditional"])
        k=r["choices"].index(r["truth"])
        return [-np.log(max(1e-12,p[k])),float(k==p.argmax())]
    fitting=[r for r in rows if not r["validation"]]
    losses=[float(np.mean([metrics(r,m)[0] for r in fitting])) for m in MIX]
    weight=MIX[int(np.argmin(losses))]
    held=[r for r in rows if r["validation"]]
    diffs={}
    for name,initial in (("opening","original"),("later","late")):
        pt=np.zeros(4)
        boot=np.zeros((24000,4))
        rng=np.random.default_rng(92408)
        for op in parent.CHAMPIONS:
            x=[]
            for r in held:
                if r["op"]!=op:continue
                old=np.array(r[initial])
                pred=(1-weight)*old+weight*np.array(r["conditional"])
                k=r["choices"].index(r["truth"])
                x.append([-np.log(old[k]),-np.log(max(1e-12,pred[k])),float(k==old.argmax()),float(k==pred.argmax())])
            x=np.array(x)
            pt+=.5*x.mean(0)
            boot+=.5*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
        delta=boot[:,[1,3]]-boot[:,[0,2]]
        diffs[name]=dict(scores=pt.tolist(),intervals=np.quantile(delta,[.025,.975],axis=0).T.tolist())
    ll,nn,ao,an=diffs["opening"]["scores"]
    gate=weight>0 and nn<=ll-.01 and an>=ao-.02
    league.write_locked(OUT/"forecast.json",dict(mix=weight,fitting_losses=losses,held=diffs,passed=gate,fixtures=rows))
    print("forecast",weight,diffs,gate,flush=True)


def lock():
    refs=[Path(__file__),OUT/"protocol.md",parent.OUT/"inputs.json",parent.OUT/"boards.json",ZIP,Path(belief.__file__)]
    lockfile=OUT/"inputs.json"
    current=dict(matrix=data.read(parent.OUT/"inputs.json")["matrix"],
                 hashes={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs if p.is_relative_to(data.ROOT)},
                 bc_sha256=league.v1.filehash(ZIP))
    if lockfile.exists() and data.read(lockfile)!=current:
        original=data.read(lockfile)
        assert original["matrix"]==current["matrix"] and original["bc_sha256"]==current["bc_sha256"]
        assert all(original["hashes"][p]==h for p,h in current["hashes"].items() if p!=str(Path(__file__).relative_to(data.ROOT)))
        lockfile=OUT/"native-label-lock.json"
    league.write_locked(lockfile,current)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,default=16)
    args=p.parse_args()
    data.init()
    RUN.mkdir(parents=True,exist_ok=True)
    lock()
    rows=data.read(parent.OUT/"boards.json")
    parent.old.exp.pool(capture,[r for r in rows if not (RUN/"labeled"/f"{r['index']}.json").exists()],args.jobs)
    summarize()

