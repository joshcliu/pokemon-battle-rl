"""Check how terminal PPO changes the pretrained command signal on the same held-out boards."""
import gzip
import pickle
import numpy as np
import torch

import mb_contextual_credit as warm
import mb_grounded_joint as grounded
import train_mb_contextual_pair as training
import train_mb_pair_ppo as ppo


@torch.no_grad()
def main():
    ppo.init()
    data = warm.dataset()
    keep = data["val"]
    d = {k:v[keep] for k,v in data.items()}
    base = d["parent"] + (d["phi"] * torch.stack([torch.as_tensor(warm.ei.fitted(int(s)), dtype=torch.float32) for s in d["seed"]])[:,None]).sum(2)
    target = d["target"]
    root_idx = torch.arange(len(target))
    learn = []
    for seed in warm.parent.SEEDS:
        before, after = (training.model(seed,u).requires_grad_(False) for u in (0,2))
        before_after = []
        for model in (before, after):
            ex = model.backbone.base.pi_features_extractor
            pred = torch.cat([model.scorer(d["obs"][i],d["actions"][i],d["phi"][i],ex) * grounded.GAIN for i in root_idx.split(32)])
            pick = (base+pred).argmax(1)
            centered = pred - pred.mean(1,keepdim=True)
            desired = target-target.mean(1,keepdim=True)
            before_after.append(dict(selected=pick,
                error=float((centered/warm.BETA-desired).square().mean()),
                correlation=float(np.corrcoef(centered.ravel(), desired.ravel())[0,1])))
        picks = [r.pop("selected") for r in before_after]
        diffs = (target[root_idx,picks[1]]-target[root_idx,picks[0]]).numpy()
        changes, kl = [], []
        for k in range(ppo.SHARDS):
            with gzip.open(training.path(seed,"context",0,k),"rb") as stream:r=pickle.load(stream)
            frames=[ppo.decode(f) for f in r["frames"][::8]]
            old = grounded.probabilities(before,frames,temperature=1.)[0]
            new = grounded.probabilities(after,frames,temperature=1.)[0]
            changes.extend((new.logits.argmax(1)!=old.logits.argmax(1)).tolist())
            # Compute on the legal support in log space. Some tiny positive probabilities
            # underflow to zero in float32 although their log probabilities are finite.
            mass = old.logits.double().exp()
            legal = old.logits.isfinite()
            assert torch.equal(legal, new.logits.isfinite())
            terms = torch.where(legal, mass * (old.logits.double() - new.logits.double()), 0.)
            divergence = terms.sum(1)
            assert torch.isfinite(divergence).all() and divergence.min() > -1e-5
            kl.extend(divergence.tolist())
        learn.append(dict(seed=seed,before=before_after[0],after=before_after[1],diffs=diffs,
            heldout_selections_changed=int((picks[0]!=picks[1]).sum()),
            ppo_rollout_probe=len(kl),rollout_top1_changed=float(np.mean(changes)),rollout_forward_kl=float(np.mean(kl))))
    keys=d["game"].numpy()
    diff=np.mean([r.pop("diffs") for r in learn],axis=0)
    totals=np.array([diff[keys==g].sum() for g in np.unique(keys)])
    counts=np.array([(keys==g).sum() for g in np.unique(keys)])
    rng=np.random.default_rng(6740101)
    ix=rng.integers(len(totals),size=(10000,len(totals)))
    ci=np.quantile(totals[ix].sum(1)/counts[ix].sum(1),[.025,.975])
    out=dict(heldout_roots=len(diff),heldout_fixtures=len(totals),per_seed=learn,
        branch_gain_after_minus_before=float(diff.mean()),paired_fixture_95=ci.tolist(),
        definition="Selection on the same four commands with the archived fixture prior fixed. This isolates scorer and encoder drift. Targets use the heuristic follow-up policies. Warm-start epoch selection used these validation rosters. Full-policy KL and top choice changes use every eighth decision in the held first PPO collection batch.")
    warm.league.v1.save(warm.data.OUT/"ppo-retention.json",out)
    print(out,flush=True)


if __name__=="__main__":
    main()

