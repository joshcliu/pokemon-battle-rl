"""Align the opponent forecast across alternate physical slot coordinate conventions."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_onpolicy_final_critic as training
import mb_roster_order_forecast as archive

s,mirror,data,league=training.s,training.symmetry,training.data,training.league
NAME="sketch5-mb-two-sided-slot-symmetry"
RUN,OUT=data.ROOT/"runs"/NAME,data.ROOT/"results"/NAME
ORIGINAL=archive.encodings
NATIVE=(False,False)
SIX="six"
FULL="twentyfour"
PATTERN=(NATIVE,(True,False),(False,True),(True,True),NATIVE,(True,True))


def inputs(view,pos,prior,count,a,b):
    raw=[]
    policy=archive.players()[0].policy
    def capture(x,actor_grad):
        assert not actor_grad
        raw.append(x)
        return torch.zeros((count,214)),None
    v=mirror.mirrored_view(view,a,b) if a or b else view
    with patch.object(policy,"get_logits",capture):
        worlds=archive.PUBLIC(v,pos,prior,count)
    assert len(raw)==1 and torch.all(raw[0]["action_mask"]==1)
    return raw[0],worlds


def rotations(raw,layout,get):
    count=len(raw[NATIVE]["observation"])
    coords=torch.arange(6)
    eye=torch.eye(6,dtype=raw[NATIVE]["observation"].dtype)
    rendered=[]
    maps=[]
    for k,(our_flip,their_flip) in enumerate(layout):
        part=raw[our_flip,their_flip]["observation"].reshape(count,12,-1)
        offset=k%6
        first,second=coords.roll(-offset),coords.roll(offset)
        x=part[:,torch.cat((first,6+second))].clone()
        x[:,:,-7:-1]=eye.repeat(2,1)
        rendered.append(x.flatten(1))
        # The actor represented by these logits is the opponent.
        ids=mirror.action_map(their_flip,our_flip).clone()
        ids[1:7]=1+first.argsort()
        maps.append((their_flip,ids))
    ob=dict(observation=torch.cat(rendered),action_mask=raw[NATIVE]["action_mask"].repeat(len(layout),1))
    logits=get(ob,actor_grad=False)[0].reshape(len(layout),count,2,107)
    out=[]
    for v,(flip,ids) in zip(logits,maps,strict=True):
        if flip:v=v[:,[1,0]]
        out.append(v.index_select(-1,ids))
    return torch.stack(out).mean(0)


@torch.no_grad()
def forecast(view,pos,prior,count,mode,capture=None):
    get=archive.players()[0].policy.get_logits
    raw0,worlds=inputs(view,pos,prior,count,*NATIVE)
    eligible=not any(view.force_switch) and all(p and not p.fainted for p in [*view.active_pokemon,*view.opponent_active_pokemon])
    raw={NATIVE:raw0}
    if eligible:
        for a,b in mirror.TRANSFORMS[1:]:
            x,alt=inputs(view,pos,prior,count,a,b)
            for before,after in zip(worlds,alt,strict=True):
                assert all(before[k]==after[k] for k in ("bench","roster","spreads"))
                assert after["moves"]==(before["moves"][::-1] if b else before["moves"])
            raw[a,b]=x
    ref=None
    if capture is not None or not eligible:
        ref=archive.ensemble(get,raw0)[0].reshape(count,2,107)
    def alternative(kind):
        if not eligible:return ref
        layout=PATTERN if kind==SIX else tuple(t for t in mirror.TRANSFORMS for _ in range(6))
        return rotations(raw,layout,get)
    if capture is None:
        result=alternative(mode)
    else:
        native=get(raw0,actor_grad=False)[0].reshape(count,2,107)
        check=rotations(raw,(NATIVE,)*6,get)
        torch.testing.assert_close(check,ref,atol=2e-6,rtol=1e-5)
        capture(native,[ref,alternative(SIX),alternative(FULL)],eligible)
        result=native
    for w,lp in zip(worlds,result.numpy(),strict=True):w["logits"]=lp.tolist()
    return worlds


def path(r,rep):
    return RUN/"forecast"/f"{r['index']}-{rep}.json"


@torch.no_grad()
def replay(task):
    r,rep=task
    dest=path(r,rep)
    if dest.exists():return
    g=data.load_gzip(data.filename(r,rep))
    play=data.context.policy(r["seed"],r["own"],r["foe"],"heuristic")
    m=data.Match()
    league.league_opponent(m,r["op"],r["own"],r["foe"])
    m.reset(r["own"],r["foe"],g["sim"],r["seat"],preview="native")
    torch.manual_seed(g["sim"]+700000000)
    states={x["request"]:x for x in g["rows"]}
    rows=[]
    for k in range(600):
        row=states.get(k)
        if row is None:
            action=play(m,m.view,data.batch_obs(m.obs()))
        else:
            def compare(native,options,eligible):
                metrics=[archive.measure(row,native,o) for o in options]
                assert all(v["supported"]==metrics[0]["supported"] for v in metrics)
                rows.append(dict(request=k,supported=metrics[0]["supported"],eligible=eligible,
                    metrics=[v["loss"][1] for v in metrics]+[v["correct"][1] for v in metrics]))
            with patch.object(data.context.ei,"public_beliefs",lambda *args:forecast(*args,mode=SIX,capture=compare)):
                action=play(m,m.view,data.batch_obs(m.obs()))
            assert action==row["actor"] and m.battle.turn==row["turn"]
        done,reward=m.step(action)
        if done:break
    assert done and reward==g["reward"] and (m.lineup,m.opponent.lineup,m.battle.turn)==(g["lineup"],g["opponent_lineup"],g["turns"])
    assert len(rows)==len(states)
    league.write_locked(dest,dict(**r,rep=rep,sim=g["sim"],lineup=m.lineup,opp_lineup=m.opponent.lineup,rows=rows))


def summarize(games):
    point=np.zeros(6);boot=np.zeros((20000,6))
    rng=np.random.default_rng(137855)
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        group=[g for g in games if g["op"]==op]
        sums=[]
        for i in sorted({g["index"] for g in group}):
            rs=[r for g in group if g["index"]==i for r in g["rows"]]
            sums.append(np.array([r["metrics"]+[int(r["supported"]),1] for r in rs]).sum(0))
        z=np.array(sums)
        def metric(x):
            return x[...,:6]/x[...,[6,6,6,7,7,7]]
        point+=w*metric(z.sum(0))
        boot+=w*metric(z[rng.integers(len(z),size=(len(boot),len(z)))].sum(1))
    orig=data.read(archive.OUT/"forecast.json")["metrics"]
    np.testing.assert_allclose(point[[0,3]],[orig[1],orig[3]],atol=.0002,rtol=0)
    valid=[i for i in (1,2) if point[i]<point[0] and point[i+3]>=point[3]-.005]
    chosen=min(valid,key=lambda i:(point[i],i)) if valid else None
    modes=("native",SIX,FULL)
    out={}
    md=["# Relabeling the opposing active slots before predicting their moves","","All public spread and reserve draws were held fixed. Predictions from each coordinate convention were mapped back to the same Pokémon, move targets and switch slots.","",
        "| Opponent forecast | Supported log loss | Exact joint command | Change in exact accuracy, points [95%] |","|---|---:|---:|---:|"]
    for i,key in enumerate(modes):
        ci=np.quantile(boot[:,i+3]-boot[:,3],[.025,.975])
        out[key]=dict(nll=point[i],accuracy=point[i+3],accuracy_ci=ci.tolist(),loss_ci=np.quantile(boot[:,i]-boot[:,0],[.025,.975]).tolist())
        md.append(f"| {key} | {point[i]:.4f} | {point[i+3]:.2%} | {100*(point[i+3]-point[3]):+.2f} [{100*ci[0]:+.2f}, {100*ci[1]:+.2f}] |")
    rs=[r for g in games for r in g["rows"]]
    md+=["",f"The archived policy reproduced its actions across all {len(games)} full replays. Of {len(rs)} scored decisions, {sum(r['eligible'] for r in rs)} had two living active Pokémon on each side and allowed relabeling.","",
         ("The "+modes[chosen]+" forecast qualified for the full-game factorial." if chosen else "Neither changed forecast met the full-game comparison threshold."),"",
         "[Protocol](protocol.md) · [All forecast outcomes, native fours, teams and fixture seeds](forecast.json)"]
    league.write_locked(OUT/"forecast.json",dict(selected=modes[chosen] if chosen else None,metrics=out,games=games))
    (OUT/"forecast.md").write_text("\n".join(md)+"\n")
    if not chosen:(OUT/"README.md").write_text("\n".join(md)+"\n")
    print("\n".join(md[4:13]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,default=24)
    args=p.parse_args()
    data.init()
    rows=[r for r in data.fixture_bank() if r["validation"]]
    refs=[Path(__file__),OUT/"protocol.md",Path(archive.__file__),Path(mirror.__file__),
          archive.OUT/"forecast.json",training.OUT/"inputs.json",league.OUT/"weights.json"]
    league.write_locked(OUT/"inputs.json",dict(matrix=data.read(training.OUT/"inputs.json")["matrix"],
        fixtures=rows,hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs}))
    tasks=[(r,j) for r in rows for j in range(2)]
    s.old.exp.pool(replay,[t for t in tasks if not path(*t).exists()],args.jobs)
    summarize([data.read(path(*t)) for t in tasks])

