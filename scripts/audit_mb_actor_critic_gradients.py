"""Compare PPO and value gradients on the last shared encoder block before each update."""
from pathlib import Path

import numpy as np
import torch

import mb_onpolicy_final_critic as study

data,league=study.data,study.league


def records(seed,u):
    arm=study.ARMS[1]
    fixtures=[r for r in data.read(study.OUT/"inputs.json")["training"] if (r["seed"],r["update"])==(seed,u)]
    mix=data.read(league.OUT/"weights.json")["weights"]
    states=[]
    for r in fixtures:
        g=data.load_gzip(study.episode_path(r,arm))
        ep=g["rows"]
        carry=0.
        seq=[]
        for j in reversed(range(len(ep))):
            v=ep[j]["value"]
            next_v=ep[j+1]["value"] if j+1<len(ep) else g["score"]
            carry=next_v-v+.95*carry
            seq.append((ep[j],carry,carry+v,mix[r["op"]]/sum(x["op"]==r["op"] for x in fixtures)))
        states.extend(reversed(seq))
    return states


def measure(seed,u):
    states=records(seed,u)
    examples,advantages,targets,weights=zip(*states,strict=True)
    a=torch.tensor([x["action"] for x in examples])
    old=torch.tensor([x["lp"] for x in examples])
    adv=torch.tensor(advantages,dtype=torch.float32)
    targets=torch.tensor(targets,dtype=torch.float32)
    w=torch.tensor(weights,dtype=torch.float32)
    w/=w.mean()
    adv-= (adv*w).mean()
    adv/= (adv.square()*w).mean().sqrt().clamp_min(.03)
    model=study.model(seed,study.ARMS[1],u)
    layer=tuple(model.core.encoder.pokemon_encoder.layers[-1].parameters())
    gradient_rows=[]
    batches=torch.randperm(len(examples),generator=torch.Generator().manual_seed(229122+10*u+seed)).split(32)[:6]
    for ix in batches:
        f=[examples[int(i)]["example"] for i in ix]
        lp,v=model(f,True)
        idx=torch.arange(len(ix))
        torch.testing.assert_close(lp[idx,a[ix]],old[ix],atol=.00006,rtol=.00001)
        ratio=(lp[idx,a[ix]]-old[ix]).exp()
        ref=torch.from_numpy(np.stack([b["start"] for b in f])).log_softmax(1)
        kld=(lp.exp()*(lp-ref)).sum(1)
        actor=(w[ix]*(-torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix])+.08*kld)).mean()
        value=(.5*w[ix]*(v-targets[ix]).square()).mean()
        def flat(obj,retain):
            return torch.cat([g.detach().double().flatten() for g in torch.autograd.grad(obj,layer,retain_graph=retain)])
        g=flat(actor,True)
        h=flat(value,False)
        ga,gv=float(g.norm()),float(h.norm())
        c=float(g.dot(h)/(ga*gv)) if min(ga,gv)>1e-14 else None
        gradient_rows.append(dict(actor_norm=ga,value_norm=gv,cosine=c,ratio=gv/ga if ga else None))
    return dict(seed=seed,update=u+1,rows=gradient_rows)


def main():
    paths=[Path(__file__),study.OUT/"native-order-lock.json",*[study.ckpt(seed,study.ARMS[1],u) for u in (1,2) for seed in data.SEEDS]]
    stats=[measure(seed,u) for u in range(3) for seed in data.SEEDS]
    league.write_locked(study.OUT/"gradient-audit.json",dict(results=stats,hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in paths}))
    md=["# Do actor and critic gradients agree?","",
        "Before each actual PPO update, recompute the two gradients separately on six fixed minibatches per checkpoint. Both gradients use the training code's advantage normalization, episode weighting and loss coefficients. The actor gradient includes its KL penalty. Norms and cosines refer to the same trainable transformer block. A negative cosine means a first-order step for one loss points uphill on the other for that minibatch.","",
        "| Before update | Minibatches | Median gradient cosine | Opposing gradients | Median value / actor gradient norm |","|---:|---:|---:|---:|---:|"]
    for u in range(1,4):
        vals=[j for row in stats if row["update"]==u for j in row["rows"]]
        cos=[j["cosine"] for j in vals if j["cosine"] is not None]
        median=f"{np.median(cos):+.3f}" if cos else "Undefined (zero value gradient)"
        md.append(f"| {u} | {len(vals)} | {median} | {sum(v<0 for v in cos)} / {len(cos)} | {np.median([j['ratio'] for j in vals]):.3f} |")
    md+=["","The zero-initialized value head initially sends no gradient into the encoder. The sign diagnostic concerns individual minibatches and does not by itself establish an effect on game wins.","",
        "[Per-seed gradient measurements](gradient-audit.json) · [Matched win rates](README.md) · [Out-of-sample critic calibration](critic-calibration.md)"]
    (study.OUT/"gradient-audit.md").write_text("\n".join(md)+"\n")
    print("\n".join(md[4:9]),flush=True)


if __name__=="__main__":
    data.init()
    main()

