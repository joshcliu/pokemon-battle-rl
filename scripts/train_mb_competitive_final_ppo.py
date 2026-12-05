"""Fit a residual joint-order policy to all matched terminal returns on the deployed shortlist."""
import argparse
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch import nn

import mb_competitive_final_ppo as s

data,league,actor=s.data,s.league,s.actor
ARMS=(s.UNIFORM,s.TARGETED)
KINDS=("uniform","targeted")
TEMPERATURE=.065


class FinalPolicy(nn.Module):
    def __init__(self,seed):
        super().__init__()
        self.core=actor.load(seed,s.original.fit.TARGET,actor.UPDATES)
        self.public=nn.Linear(10,1,bias=False)
        nn.init.zeros_(self.public.weight)

    def forward(self,examples):
        frames=[e["frame"] for e in examples]
        raw=self.core(frames)[0]
        frozen=torch.from_numpy(np.stack([e["frozen"] for e in examples]))
        features=torch.from_numpy(np.stack([e["public"] for e in examples]))
        values=torch.from_numpy(np.stack([e["start"] for e in examples]))
        delta=raw-frozen
        centered=features-features[:, :1]
        return values+(delta-delta[:, :1])+self.public(5*centered).squeeze(-1)


@torch.no_grad()
def prepare(seed,frame,public,win):
    model=actor.frozen(seed,s.original.fit.TARGET,actor.UPDATES)
    z=model([frame])[0][0].numpy()
    w=np.asarray(win,dtype=float)
    return dict(frame=frame,frozen=z.copy(),public=public,start=np.asarray((w-w[0])/TEMPERATURE,np.float32))


def path(arm,seed):
    return s.RUN/"models"/f"{arm}-{seed}.pt"


@lru_cache(maxsize=8)
def trained(arm,seed):
    ck=torch.load(path(arm,seed),map_location="cpu",weights_only=True)
    assert (ck["arm"],ck["seed"])==(arm,seed)
    policy=FinalPolicy(seed)
    policy.load_state_dict(ck["model"])
    return policy.eval().requires_grad_(False)


def bank(seed):
    terminals={(r["index"],r["request"],r["draw"]):r for r in data.read(s.OUT/"returns.json")["rows"]}
    output=[]
    for row in data.read(s.OUT/"boards.json"):
        boards=data.load_gzip(s.rootfile(row["index"]))["kept"]
        samples={}
        for kind,b in boards.items():
            frame=b["frames"][seed]
            np.testing.assert_array_equal(frame["pairs"],b["actions"])
            draws=6 if row["validation"] else 4
            packets=[terminals[row["index"],b["request"],d] for d in range(draws)]
            assert all(p["digest"]==b["digest"] for p in packets)
            samples[kind]=dict(example=prepare(seed,frame,b["public"],b["win"]),y=np.array([p["scores"] for p in packets]))
        output.append(dict(**row,samples=samples))
    return output


def train(seed):
    cases=[r for r in bank(seed) if not r["validation"]]
    for arm,kind in zip(ARMS,KINDS,strict=True):
        record=s.OUT/f"{arm}-{seed}.json"
        if record.exists():
            assert data.read(record)["sha256"]==league.v1.filehash(path(arm,seed))
            continue
        rows=[r["samples"][kind] for r in cases]
        batch=[r["example"] for r in rows]
        y=torch.tensor(np.stack([r["y"].mean(0) for r in rows]),dtype=torch.float32)
        model=FinalPolicy(seed).eval()
        rng=np.random.default_rng(793101+seed)
        weights=rng.exponential(size=len(rows))
        for op in s.CHAMPIONS:
            ix=np.array([r["op"]==op for r in cases])
            weights[ix]*=.5/weights[ix].sum()
        w=torch.tensor(weights*len(rows),dtype=torch.float32)
        gen=torch.Generator().manual_seed(812720+seed)
        ids=torch.arange(len(rows))
        def logits(ix):
            return model([batch[int(j)] for j in ix])
        def all_logits():
            return torch.cat([logits(ix) for ix in ids.split(24)])
        with torch.no_grad():
            # Compare each frame singly: float reduction order in batched attention can vary slightly.
            old=torch.from_numpy(np.stack([b["start"] for b in batch])).log_softmax(1)
            torch.testing.assert_close(all_logits().log_softmax(1),old,atol=2e-5,rtol=1e-5)
            assert (old.argmax(1)==0).all()
        prob=old.exp()
        adv=y-(prob*y).sum(1,keepdim=True)
        adv/=adv.square().mean().sqrt().clamp_min(.03)
        opt=torch.optim.AdamW([{"params":model.core.encoder.pokemon_encoder.layers[-1].parameters(),"lr":3e-5},
                                {"params":model.core.head.parameters(),"lr":3e-4},
                                {"params":model.public.parameters(),"lr":.014}],eps=1e-5,weight_decay=.001)
        curves=[]
        for epoch in range(6):
            for ix in ids[torch.randperm(len(ids),generator=gen)].split(16):
                lp=logits(ix).log_softmax(1)
                ratio=(lp-old[ix]).exp()
                clip=torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix])
                kl=(prob[ix]*(old[ix]-lp)).sum(1)
                loss=(w[ix]*(-(prob[ix]*clip).sum(1)+.10*kl)).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            with torch.no_grad():
                lp=all_logits().log_softmax(1)
                curves.append(dict(epoch=epoch+1,kl=float((w*(prob*(old-lp)).sum(1)).mean()),
                    changed=int((lp.argmax(1)!=0).sum()),expected_gain=float((w*((lp.exp()-prob)*y).sum(1)).mean())))
        dest=path(arm,seed)
        dest.parent.mkdir(exist_ok=True,parents=True)
        tmp=dest.with_suffix(".tmp")
        torch.save(dict(arm=arm,seed=seed,model=model.state_dict()),tmp)
        tmp.replace(dest)
        league.write_locked(record,dict(seed=seed,arm=arm,curves=curves,sha256=league.v1.filehash(dest)))


@torch.no_grad()
def summarize():
    records=[]
    for seed in data.SEEDS:
        for r in bank(seed):
            if not r["validation"] or r["seed"]!=seed:
                continue
            for kind in KINDS:
                sample=r["samples"][kind]
                y=sample["y"]
                best=[int(trained(a,seed)([sample["example"]])[0].argmax()) for a in ARMS]
                chosen=y.mean(0)
                oracle=[]
                for cut in combinations(range(6),3):
                    a=list(cut)
                    b=sorted(set(range(6))-set(a))
                    j=int(y[a].mean(0).argmax())
                    oracle.append((y[b,j]-y[b,0]).mean())
                records.append(dict(index=r["index"],op=r["op"],kind=kind,picks=best,metrics=[
                    chosen[best[0]]-chosen[0],chosen[best[1]]-chosen[0],chosen[best[1]]-chosen[best[0]],np.mean(oracle),
                    float(best[0]!=0),float(best[1]!=0)]))
    result={}
    for kind in KINDS:
        point=np.zeros(6)
        boot=np.zeros((24000,6))
        rng=np.random.default_rng(710274)
        for op in s.CHAMPIONS:
            x=np.array([r["metrics"] for r in records if r["kind"]==kind and r["op"]==op])
            assert len(x)==24
            point+=.5*x.mean(0)
            boot+=.5*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
        result[kind]={k:dict(mean=point[j],interval=np.quantile(boot[:,j],[.025,.975]).tolist())
               for j,k in enumerate(("uniform","targeted","targeted_minus_uniform","split_gain","uniform_changed","targeted_changed"))}
    league.write_locked(s.OUT/"branches.json",dict(results=result,fixtures=records))
    print("held",result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,default=4)
    a=p.parse_args()
    data.init()
    files=[Path(__file__),s.OUT/"inputs.json",s.OUT/"returns.json",s.OUT/"boards.json"]
    league.write_locked(s.OUT/"fit-lock.json",{str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files})
    s.old.exp.pool(train,list(data.SEEDS),a.jobs)
    summarize()

