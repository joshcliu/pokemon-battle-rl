"""Offline expectile policy improvement for the logged joint commands of a doubles searcher."""
import argparse
import copy
import functools
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import mb_joint_iql_data as data
import mb_tactical_trust as trust

ARMS = ("jointclone", "jointiql")
ORIGINAL = data.league.battle_policy
PLAN = data.league.plan
INPUTS = ("tokens", "slots", "pairs", "names", "features")
ACTION_WIDTH = 96


def checkpoint(seed, arm):
    return data.RUN / "models" / f"{arm}-{seed}.pt"


class JointEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 32), nn.Tanh())
        self.move = nn.Embedding(len(data.parent.move_table())+3, 24)
        self.kind = nn.Embedding(7, 8)
        self.command = nn.Sequential(nn.Linear(96, 48), nn.Tanh())
        self.joint = nn.Sequential(nn.Linear(131, ACTION_WIDTH), nn.LayerNorm(ACTION_WIDTH), nn.Tanh())

    def forward(self, tokens, slots, pairs, names, features):
        mons = self.token(tokens.float())
        mons = torch.cat((mons, torch.zeros_like(mons[:, :1])), dim=1)
        row = torch.arange(len(mons), device=mons.device)[:, None]
        slots, pairs = slots.long(), pairs.long()
        no_target = torch.full_like(slots[:, 0], 13)
        target_options = torch.stack((slots[:, 1], slots[:, 0], no_target, slots[:, 2], slots[:, 3]), 1)
        parts = []
        for s in (0, 1):
            action = pairs[:, :, s]
            kind = torch.where(action < 7, (action > 0).long(), 2 + (action-7)//20)
            target_idx = target_options.gather(1, (action-7) % 5)
            target_idx = torch.where(kind == 1, action, target_idx)
            target = mons[row, target_idx] * (kind > 0).unsqueeze(2)
            active = mons[row, slots[:, s:s+1]].expand(-1, action.shape[1], -1)
            move = self.move(names[:, :, s].long()) * (kind >= 2).unsqueeze(2)
            parts.append(self.command(torch.cat((active, target, move, self.kind(kind)), -1)))
        a, b = parts
        state = mons[:, :1].expand(-1, a.shape[1], -1)
        return self.joint(torch.cat((a+b, a*b, state, features), dim=2))


class ActionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = JointEncoder()
        self.last = nn.Linear(ACTION_WIDTH, 1)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def forward(self, *args):
        return self.last(self.encoder(*args)).squeeze(-1)


class StateValue(nn.Module):
    def __init__(self):
        super().__init__()
        self.value = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 96), nn.Tanh(), nn.Linear(96, 1))

    def forward(self, bank, ids):
        return self.value(bank["tokens"][ids, 0].float()).flatten()


def inputs(bank, ids, chosen=False):
    if not chosen:
        return [bank[k][ids] for k in INPUTS]
    move = bank["chosen"][ids]
    return [bank[k][ids] if k in ("slots", "tokens") else bank[k][ids, move][:, None] for k in INPUTS]


def log_probs(scores, valid):
    return scores.masked_fill(~valid, -torch.inf).log_softmax(1).masked_fill(~valid, 0.)


def shuffle(ids, seed, epoch):
    generator = torch.Generator().manual_seed(seed + epoch * 9137)
    return ids[torch.randperm(len(ids), generator=generator)].split(128)


def update(opt, loss, params):
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    opt.step()


def train(seed):
    if all(checkpoint(seed, a).exists() for a in ARMS) and (data.OUT/f"fit-{seed}.json").exists():
        return
    bank = torch.load(data.RUN/f"cache-{seed}.pt", map_location="cpu", weights_only=True)
    fitting = ~bank["validation"].bool()
    transitions = (fitting & ((bank["next"] >= 0) | bank["terminal"].bool())).nonzero().flatten()
    actors = (fitting & bank["search"]).nonzero().flatten()
    val = (~fitting & bank["search"]).nonzero().flatten()
    league_weights = data.read(data.league.OUT/"weights.json")["weights"]
    weights = torch.tensor([league_weights[op] for op in data.league.OPPONENTS])
    def importance(ids):
        n = torch.bincount(bank["op"][ids], minlength=len(weights)).clamp_min(1)
        return (weights * len(ids) / n)[bank["op"]]
    td_weights, actor_weights = importance(transitions), importance(actors)
    torch.manual_seed(538292+seed)
    q = nn.ModuleList([ActionHead(), ActionHead()])
    target = copy.deepcopy(q).requires_grad_(False)
    v = StateValue()
    params = list(q.parameters()) + list(v.parameters())
    opt = torch.optim.AdamW(params, lr=.00035, weight_decay=.01)
    critic_loss = []
    for epoch in range(14):
        losses = []
        for ix in shuffle(transitions, 98372+seed, epoch):
            xs = inputs(bank, ix, chosen=True)
            with torch.no_grad():
                conservative = torch.minimum(target[0](*xs), target[1](*xs)).flatten()
                live = bank["next"][ix] >= 0
                backup = bank["reward"][ix].clone()
                backup[live] += .99*v(bank, bank["next"][ix][live])
            error = conservative - v(bank, ix)
            expectile = torch.where(error >= 0, .7, .3)*error.square()
            q_errors = [(critic(*xs).flatten()-backup).square() for critic in q]
            loss = ((expectile + .5*(q_errors[0]+q_errors[1]))*td_weights[ix]).mean()
            update(opt, loss, params)
            with torch.no_grad():
                for lag, cur in zip(target.parameters(), q.parameters(), strict=True):
                    lag.lerp_(cur, .01)
            losses.append(loss.item())
        critic_loss.append(float(np.mean(losses)))
    advantage = torch.empty(len(fitting))
    with torch.no_grad():
        for ix in torch.arange(len(fitting)).split(256):
            xs = inputs(bank, ix, chosen=True)
            advantage[ix] = torch.minimum(target[0](*xs), target[1](*xs)).flatten() - v(bank, ix)
    priority = (3*advantage).clamp(max=np.log(5.)).exp()
    metrics = {}
    for arm in ARMS:
        torch.manual_seed(174621+seed)
        model = ActionHead()
        opt = torch.optim.AdamW(model.parameters(), lr=.0004, weight_decay=.01)
        params = list(model.parameters())
        curves = []
        for epoch in range(10):
            losses = []
            for ix in shuffle(actors, 185318+seed, epoch):
                b, mask = bank["base"][ix], bank["valid"][ix]
                lp = log_probs(b+model(*inputs(bank, ix)), mask)
                ref = log_probs(b, mask)
                per_action = lp.gather(1, bank["chosen"][ix, None]).flatten()
                kl = (lp.exp()*mask*(lp-ref)).sum(1)
                weights_ix = actor_weights[ix]
                if arm == "jointiql":
                    weighted = weights_ix * priority[ix]
                else:
                    weighted = weights_ix
                loss = -(weighted*per_action).sum()/weighted.sum() + .20*(weights_ix*kl).mean()
                update(opt, loss, params)
                losses.append(loss.item())
            curves.append(float(np.mean(losses)))
        rows = []
        with torch.no_grad():
            for ix in val.split(256):
                deltas = model(*inputs(bank, ix)).numpy()
                for j, t in enumerate(ix.tolist()):
                    mask = bank["valid"][t].numpy()
                    base = bank["base"][t].numpy()[mask]
                    newer = modify(base, deltas[j][mask])
                    old, new = int(base.argmax()), int(newer.argmax())
                    rows.append(dict(changed=old!=new, kl=trust.direct_kl(base,newer),
                                     old_agrees=old==bank["chosen"][t].item(), new_agrees=new==bank["chosen"][t].item()))
        assert max(r["kl"] for r in rows) < .050001
        metrics[arm] = dict(actor_loss=curves, validation_decisions=len(rows),
                       validation={k:float(np.mean([r[k] for r in rows])) for k in rows[0]})
        data.grounded.atomic(checkpoint(seed,arm), dict(seed=seed, arm=arm, model=model.state_dict()))
    data.grounded.atomic(data.RUN/"models"/f"critics-{seed}.pt", dict(q=q.state_dict(), value=v.state_dict(), target=target.state_dict()))
    data.league.v1.save(data.OUT/f"fit-{seed}.json", dict(seed=seed, metrics=metrics, critic_loss=critic_loss,
         advantage_weight_quantiles=torch.quantile(priority[actors],torch.tensor([0.,.1,.5,.9,1.])).tolist(),
         validation=val.numel(), td_decisions=len(transitions), actor_decisions=len(actors)))
    print(seed, "fit", len(transitions), len(actors), metrics, flush=True)


def modify(base, delta):
    scale, _ = trust.bounded(base, delta)
    return np.asarray(base)+min(1., scale)*np.asarray(delta)


@functools.lru_cache(maxsize=8)
def learner(seed, arm):
    ck = torch.load(checkpoint(seed,arm), map_location="cpu", weights_only=True)
    assert (ck["seed"],ck["arm"]) == (seed,arm)
    m = ActionHead()
    m.load_state_dict(ck["model"])
    return m.eval().requires_grad_(False)


def policy(seed, own, foe, kind, arm):
    ordinary = ORIGINAL(kind, seed, own, foe, "candidate")
    if kind == "actor":
        return ordinary
    net = learner(seed,arm)
    @torch.no_grad()
    def choose(match, view, obs):
        def rerank(transformer, raw, board, s, prior, beta):
            saved = {}
            def distribution(m, x):
                pairs, logp = data.parent.ARCHIVED_DISTRIBUTION(m, x)
                saved["logp"] = logp
                return pairs, logp
            def public_mechanics(v, p):
                phi = data.parent.mechanics(v, p)
                saved["bias"] = phi @ data.logged.ei.fitted(s)
                return phi
            enc = transformer.base.pi_features_extractor
            tokens = []
            with patch.object(data.logged.ei, "distribution", distribution), patch.object(data.logged.ei, "mechanics", public_mechanics), enc.pokemon_encoder.register_forward_hook(lambda _m,_x,y:tokens.append(y)):
                original = PLAN(transformer,raw,board,s,prior,beta)
            if original["ids"] is None:
                return original
            assert tokens
            ids = original["ids"]
            actions = original["pairs"][ids]
            names = data.parent.semantics(board,actions)[np.arange(2), actions.numpy()]
            lp = (saved["logp"]+torch.as_tensor(saved["bias"],dtype=torch.float32)).log_softmax(0)[ids]
            values = torch.as_tensor(original["values"],dtype=torch.float32)
            xyz = torch.stack((values, lp.clamp(-20,0)/10, torch.ones_like(lp)),1)[None]
            baseline = ((lp+40*(values-values.max()))/data.logged.TEMPERATURE).numpy()
            baseline -= baseline.max()
            original_idx = int(np.argmax(original["values"]+original["gap"]))
            assert baseline[original_idx] >= baseline.max()-2e-5
            delta = net(tokens[0].half(),data.actor_tokens(raw["observation"]),actions[None],
                        torch.from_numpy(names.copy())[None],xyz)[0].numpy()
            updated = modify(baseline,delta)
            picked = original_idx if updated[original_idx] >= updated.max()-1e-8 else int(updated.argmax())
            return {**original, "action": actions[picked].tolist()}
        with patch.object(data.league,"plan",rerank):
            return ordinary(match,view,obs)
    return choose


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("seed", type=int, choices=data.SEEDS)
    args = ap.parse_args()
    data.logged.base.init()
    train(args.seed)

