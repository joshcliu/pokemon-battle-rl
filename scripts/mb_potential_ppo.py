"""Online PPO with terminal-only, potential-shaped, or critic-only feedback."""
import argparse
import copy
import hashlib
from pathlib import Path

import numpy as np
import torch
from mb_expert_iteration import policy
from mb_joint_mechanics_ppo import BLOCK, STREAMS, Stream as ParentStream, joint, options
from mb_long_state import load_progress, save_progress
from mb_policy_iteration_eval import SEEDS
from mb_potential import ARMS, OUT, RUN, STEPS, potential
from mb_residual_preview import save
from mb_rollout_branches import pairing
from mb_roster_ppo import batch
from vgc_posttrain import atomic_rows

GAMMA, LAMBDA = .99, .95


class Stream(ParentStream):
    def reset(self):
        game = STREAMS * len(self.episodes) + self.index
        own, foe, seat = pairing(self.seed, 560 * 16 + game)
        if game % 4 in (1, 2):
            own, foe = foe, own
        sim = 1_080_000_000 + 1_000_000 * self.seed + game
        self.setup = (own, foe, sim, seat)
        self.history = []
        self.match.reset(*self.setup, preview="native")
        self.record = dict(own=Path(own).stem, foe=Path(foe).stem, sim=sim, side=seat)


def folder(arm, seed):
    return RUN / f"{arm}-{seed}"


def learn_model(arm, seed):
    model = copy.deepcopy(policy(seed, 2)).eval().requires_grad_(True)
    model.register_parameter("phi_coef", torch.nn.Parameter(torch.zeros(()), requires_grad=arm=="critic"))
    return model


def compute_targets(raw_rewards, done, value, phi, arm):
    cont = (~done).float()
    shift = GAMMA * cont * phi[1:] - phi[:-1]
    reward = raw_rewards + shift if arm == "shaped" else raw_rewards
    delta = reward + GAMMA * cont * value[1:] - value[:-1]
    if arm == "shaped":
        equiv = raw_rewards + GAMMA * cont * (value[1:] + phi[1:]) - (value[:-1] + phi[:-1])
        torch.testing.assert_close(delta, equiv, atol=1e-5, rtol=1e-5)
    adv = torch.empty_like(value[:-1])
    carry = 0
    for t in range(len(adv)-1,-1,-1):
        carry = delta[t] + GAMMA * LAMBDA * cont[t] * carry
        adv[t] = carry
    return adv.flatten(), (adv + value[:-1]).flatten()


def train(arm, seed, limit):
    torch.set_num_threads(1)
    dest = folder(arm, seed)
    dest.mkdir(parents=True,exist_ok=True)
    model = learn_model(arm, seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-5)
    streams = [Stream(seed, i) for i in range(STREAMS)]
    gen = torch.Generator().manual_seed(93110 + seed)
    torch.manual_seed(83333 + seed)
    logs = []
    try:
        if (dest / "progress.pt").is_file():
            logs = load_progress(dest, model, opt, gen, streams)
        start = logs[-1]["steps"] if logs else 0
        for end in range(start + BLOCK, limit+1, BLOCK):
            frames, moves, probs, values, phis, dones, rewards = [], [], [], [], [], [], []
            first_hash = hashlib.sha256() if end==BLOCK else None
            with torch.no_grad():
                for _ in range(BLOCK//STREAMS):
                    raw = [s.match.obs() for s in streams]
                    group = [options(model.base, ob, s.match.view, seed) for ob,s in zip(raw,streams)]
                    dist, v, pairs = joint(model,group,temperature=1.)
                    ix = dist.sample()
                    act = pairs[torch.arange(STREAMS),ix]
                    if first_hash is not None:
                        first_hash.update(batch(raw)["observation"].numpy().tobytes())
                        first_hash.update(act.numpy().tobytes())
                    ph = potential(raw) if arm!="terminal" else torch.zeros_like(v)
                    frames.extend(group)
                    moves.extend(ix.tolist())
                    probs.extend(dist.log_prob(ix).tolist())
                    values.append(v + model.phi_coef*ph if arm=="critic" else v)
                    phis.append(ph)
                    dr = [s.step(a) for s,a in zip(streams,act.tolist())]
                    done,r = zip(*dr,strict=True)
                    dones.append(done)
                    rewards.append(r)
                raw = [s.match.obs() for s in streams]
                tail = model.base.predict_values(batch(raw)).flatten()
                tail_phi = potential(raw) if arm!="terminal" else torch.zeros_like(tail)
                values.append(tail + model.phi_coef*tail_phi if arm=="critic" else tail)
                ph = torch.stack(phis+[tail_phi])
                r,done = torch.tensor(rewards,dtype=torch.float32),torch.tensor(dones,dtype=torch.bool)
                advantage,target = compute_targets(r,done,torch.stack(values),ph,arm)
                norm = (advantage-advantage.mean())/advantage.std().clamp_min(1e-6)
                obsphi = ph[:-1].flatten()
                action,old = torch.tensor(moves), torch.tensor(probs)
            for epoch in range(3):
                for j, idx in enumerate(torch.randperm(BLOCK,generator=gen).split(64)):
                    dist,pred,_ = joint(model,[frames[i] for i in idx.tolist()],temperature=1.)
                    lp = dist.log_prob(action[idx])
                    if epoch==0 and j==0 and end==BLOCK:
                        torch.testing.assert_close(lp.detach(),old[idx],atol=2e-4,rtol=1e-4)
                    if arm=="critic":
                        pred = pred + model.phi_coef*obsphi[idx]
                    ratio = (lp-old[idx]).exp()
                    pg = torch.minimum(ratio*norm[idx],ratio.clamp(.8,1.2)*norm[idx]).mean()
                    loss = -pg + .5*(pred-target[idx]).square().mean() - .005*dist.entropy().mean()
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True)
                    opt.step()
            logs.append(dict(steps=end, games=sum(len(s.episodes) for s in streams), wins=int((r==1).sum()),
                             loss=float(loss.detach()),phi_coef=float(model.phi_coef.detach()),
                             first_rollout_sha=first_hash.hexdigest() if first_hash else ""))
            if end==BLOCK or end%4096==0:
                atomic_rows(OUT/"training"/f"{arm}-{seed}.csv",logs)
                print(arm,seed,end,logs[-1]["games"],flush=True)
            if end in STEPS:
                save(dest/f"policy-{end}.pt",dict(model=model.state_dict(),arm=arm,seed=seed,steps=end))
            if end%8192==0 or end==limit:
                save_progress(dest,model,opt,gen,streams,logs)
        if limit==STEPS[-1]:
            atomic_rows(dest/"episodes.csv",[e for s in streams for e in s.episodes])
    finally:
        for stream in streams:
            stream.match.battle.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm",choices=ARMS)
    p.add_argument("seed",type=int,choices=SEEDS)
    p.add_argument("--limit",type=int,default=STEPS[-1],choices=(BLOCK,*STEPS))
    args=p.parse_args()
    train(args.arm,args.seed,args.limit)
