"""Train joint-order overrides with equivalent Pokémon slot representations."""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

import mb_final_order_symmetry as coord
import train_mb_terminal_override as fit

s,study,data,league = coord.s,coord.study,coord.data,coord.league
NAME = "sketch5-mb-augmented-joint-actor"
OUT,RUN = data.ROOT/"results"/NAME,data.ROOT/"runs"/NAME
FIXED,NATIVE = study.FIXED,study.DEEP
AVERAGE,AUGMENT,BOTH = "averagenativeoverride","augmentedjointoverride","averageaugmentedoverride"
ARMS=(FIXED,NATIVE,AVERAGE,AUGMENT,BOTH)


def lock():
    source=data.read(study.OUT/"inputs.json")
    prior=data.read(study.parent.OUT/"native-order-lock.json")
    base=data.read(s.OUT/"inputs.json")
    credit=study.credit
    panels=(source["cases"],source["matrix"],prior["matrix"],base["cases"],base["matrix"],data.fixture_bank(),
            s.old.base.matrix(),s.prior.fresh_matrix(),s.old.matrix(),data.read(credit.OUT/"inputs.json")["matrix"],
            data.read(credit.replication.OUT/"inputs.json")["matrix"],
            data.read(credit.replication.control.OUT/"inputs.json")["matrix"],data.read(s.prior.risk.OUT/"inputs.json")["matrix"])
    used={tuple(sorted((r["own"],r["foe"]))) for group in panels for r in group}
    rng=np.random.default_rng(9017834)
    matrix=[]
    for i in range(64):
        for _ in range(100000):
            a,b=rng.choice(base["validation_teams"],2,replace=False).tolist()
            key=tuple(sorted((a,b)))
            if key not in used:break
        else:raise ValueError("insufficient team pairs")
        used.add(key)
        for j,(own,foe) in enumerate(((a,b),(b,a))):
            matrix.append(dict(source["matrix"][2*i+j],own=own,foe=foe,sim=1801030000+37*i+j))
    files=[Path(__file__),OUT/"protocol.md",study.OUT/"boards.json",study.OUT/"returns.json",
           *[fit.path(k,NATIVE) for k in data.SEEDS],league.OUT/"weights.json"]
    league.write_locked(OUT/"inputs.json",dict(matrix=matrix,hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files}))


def other_view(native,view,raw,seed,ally,foe):
    mirror=coord.mirror
    pairs=torch.from_numpy(native["frame"]["pairs"].astype(np.int64))
    target=mirror.map_pairs(pairs,ally,foe)
    assert torch.equal(mirror.map_pairs(target,ally,foe),pairs)
    ob=mirror.transformed(view,raw,ally,foe)
    v=mirror.mirrored_view(view,ally,foe)
    legal,_=mirror.NATIVE(s.ei.policy(seed,2),ob)
    options=set(map(tuple,legal.tolist()))
    if any(tuple(a) not in options for a in target.tolist()):return None
    # The frozen differential cancels the additive base exactly. Zero works in every coordinate system.
    f=dict(obs=ob["observation"][0].numpy(),pairs=target.numpy().astype(np.int16),
           phi=s.ei.mechanics(v,target).astype(np.float32),base=np.zeros(2,np.float32))
    return dict(features=native["features"],frame=f)


def viewfile(i):return RUN/"views"/f"{i}.pkl.gz"


@torch.no_grad()
def recover(r):
    dest=viewfile(r["index"])
    if dest.exists():return
    g=data.load_gzip(study.rootfile(r["index"]))
    b=g["board"]
    m=data.Match(independent=True)
    try:
        league.league_opponent(m,r["op"],r["own"],r["foe"])
        m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
        assert (m.lineup,m.opponent.lineup)==(r["lineup"],r["opp_lineup"])
        for t in b["prefix"]:m.battle.step(t["choices"])
        obs=m.obs()
        assert data.old.digest(obs)==b["digest"] and b["turn"]==m.battle.turn
        base=fit.pack(b["example"],b["challenger"])
        np.testing.assert_array_equal(base["frame"]["obs"],obs["observation"])
        np.testing.assert_array_equal(base["frame"]["pairs"],b["actions"])
        views=[base]+[other_view(base,m.view,data.batch_obs(obs),r["seed"],a,f) for a,f in coord.mirror.TRANSFORMS[1:]]
        missing=sum(x is None for x in views)
        data.save_gzip(dest,dict(index=r["index"],digest=b["digest"],missing=missing,views=[base if x is None else x for x in views]))
    finally:m.battle.close()


def recover_all(jobs):
    boards=[r for r in data.read(study.OUT/"boards.json") if r["board"] and not r["validation"]]
    s.old.exp.pool(recover,[r for r in boards if not viewfile(r["index"]).exists()],jobs)
    league.write_locked(OUT/"views.json",[dict(index=r["index"],digest=r["board"]["digest"],
                 unsupported=data.load_gzip(viewfile(r["index"]))["missing"],sha256=league.v1.filehash(viewfile(r["index"]))) for r in boards])


def path(seed):return RUN/"models"/f"augmented-{seed}.pt"


@lru_cache(maxsize=4)
def frozen(seed):
    ck=torch.load(path(seed),weights_only=True,map_location="cpu")
    assert ck["seed"]==seed
    m=fit.Override(seed,True)
    m.load_state_dict(ck["state"])
    return m.eval().requires_grad_(False)


@torch.no_grad()
def recenter(rows,seed):
    original=s.actor.frozen(seed,s.original.fit.TARGET,s.actor.UPDATES)
    for start in range(0,len(rows),32):
        batch=rows[start:start+32]
        scores=original([r["frame"] for r in batch])[0].numpy()
        for r,z in zip(batch,scores,strict=True):r["original"]=z.copy()


def train(seed):
    boards=[r for r in data.read(study.OUT/"boards.json") if r["board"] and not r["validation"]]
    vectors=[[dict(v) for v in data.load_gzip(viewfile(r["index"]))["views"]] for r in boards]
    packets={(r["index"],r["draw"]):r["scores"] for r in data.read(study.OUT/"returns.json")["rows"]}
    q=np.array([[packets[r["index"],d] for d in range(4)] for r in boards]).mean(1)
    y=torch.tensor(q[:,1]-q[:,0],dtype=torch.float32)
    for k in range(4):recenter([v[k] for v in vectors],seed)
    weights=np.random.default_rng(345230+seed).exponential(size=len(boards))
    for op,portion in data.read(league.OUT/"weights.json")["weights"].items():
        group=np.array([r["op"]==op for r in boards])
        weights[group]*=portion/weights[group].sum()
    w=torch.tensor(weights*len(boards),dtype=torch.float32)
    m=fit.Override(seed,True).eval()
    reference=fit.frozen(seed,NATIVE)
    m.center.copy_(reference.center)
    m.scale.copy_(reference.scale)
    optim=torch.optim.AdamW([{"params":m.public.parameters(),"lr":.007},
          {"params":m.core.encoder.pokemon_encoder.layers[-1].parameters(),"lr":2e-5},
          {"params":m.core.head.parameters(),"lr":1e-4}],eps=1e-5,weight_decay=.01)
    gen=torch.Generator().manual_seed(305827+seed)
    rotations=np.random.default_rng(904371+seed).integers(4,size=len(boards))
    use=np.zeros((len(boards),4),int)
    for epoch in range(8):
        for ix in torch.randperm(len(boards),generator=gen).split(32):
            batch=[]
            for i in ix.tolist():
                view=(rotations[i]+epoch)%4
                batch.append(vectors[i][view]);use[i,view]+=1
            z=m(batch);prob=z.sigmoid()
            kl=prob*torch.nn.functional.logsigmoid(z)+(1-prob)*torch.nn.functional.logsigmoid(-z)+np.log(2)
            loss=(w[ix]*(-prob*y[ix]+.12*kl)).mean()+.012*m.public.weight.square().sum()
            optim.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            optim.step()
    assert np.all(use==2)
    dest=path(seed)
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(".tmp")
    torch.save(dict(seed=seed,state=m.state_dict()),tmp);tmp.replace(dest)
    league.write_locked(OUT/"models"/f"{seed}.json",dict(seed=seed,boards=len(boards),views=4,epochs=8,uses_per_board=use[0].tolist(),sha256=league.v1.filehash(dest)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("lock","views","fit"))
    p.add_argument("--jobs",type=int,default=20)
    a=p.parse_args()
    data.init();RUN.mkdir(parents=True,exist_ok=True)
    if a.stage=="lock":lock()
    elif a.stage=="views":recover_all(a.jobs)
    else:s.old.exp.pool(train,list(data.SEEDS),a.jobs)

