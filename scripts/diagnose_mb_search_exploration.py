"""Measure the action support and exploration of the search-conditioned PPO behavior policy."""
import gzip
import pickle
import numpy as np
import torch
import train_mb_search_policy_ppo as s

@torch.no_grad()
def main():
    s.base.init()
    rows=[]
    for seed in s.parent.SEEDS:
        for u in range(2):
            actor=s.behavior(seed,u)
            for k in range(s.SHARDS):
                with gzip.open(s.shard(seed,u,k),"rb") as f:r=pickle.load(f)
                frames=[s.base.decode(x) for x in r["fs"]]
                dist,v=s.evaluate_frames(actor,frames,r["choices"],r["q"],r["means"])
                act=torch.tensor(r["a"]);torch.testing.assert_close(dist.log_prob(act),torch.tensor(r["old"]),atol=.0003,rtol=.0001)
                prior,_,_=s.parent.probabilities(actor,frames,temperature=1.)
                for i,f in enumerate(frames):
                    if not np.isfinite(r["means"][i]):continue
                    ids=np.asarray(r["choices"][i]);weights=dist.probs[i,:len(ids)]
                    pr=prior.probs[i,:len(f[1])];idx=ids[int(act[i])]
                    chosen_greedy=bool(int(act[i])==int(weights.argmax()))
                    arg_prior=int(pr.argmax())
                    rows.append([len(f[1]),len(ids),float(pr[ids].sum()),float(weights.max()),
                                 float(weights.square().sum().reciprocal()),chosen_greedy,
                                 int(ids[int(weights.argmax())])!=arg_prior,int(idx)!=arg_prior,
                                 r["means"][i],r["returns"][i]])
    a=np.asarray(rows)
    stats=dict(total=2*s.BLOCK*len(s.parent.SEEDS),searched=len(a),fallback=2*s.BLOCK*len(s.parent.SEEDS)-len(a),
          median_legal=float(np.median(a[:,0])),mean_shortlist=float(a[:,1].mean()),mean_prior_mass=float(a[:,2].mean()),
          mean_p_top=float(a[:,3].mean()),fraction_top_above_95=float((a[:,3]>.95).mean()),
          median_effective_choices=float(np.median(a[:,4])),sampled_greedy=float(a[:,5].mean()),
          search_greedy_differs_from_prior=float(a[:,6].mean()),sample_differs_from_prior=float(a[:,7].mean()),
          search_baseline_vs_GAE_target_correlation=float(np.corrcoef(a[:,8],a[:,9])[0,1]))
    s.league.v1.save(s.OUT/"exploration-4096.json",stats);print(stats,flush=True)

if __name__=="__main__":main()

