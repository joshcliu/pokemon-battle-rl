"""Train an outcome critic and an offline policy on counterfactual joint moves."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import eval_mb_full_menu_374 as parent

data, full, study, league = parent.data, parent.full, parent.study, parent.league
NAME = "sketch5-mb-neural-move-critic"
OUT, RUN = data.ROOT / "results" / NAME, data.ROOT / "runs" / NAME
DIRECT, POLICY = "neural-action-value", "critic-reward-policy"
CHECKPOINT = OUT / "models.pt"
REPLICAS = 16
STEPS = 80
TEMPERATURE = 0.05


class MoveNetwork(nn.Module):
    """Score a joint command using the board and a permutation-invariant menu summary."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.board = nn.Sequential(nn.Linear(112, 16), nn.Tanh())
        self.move = nn.Sequential(nn.Linear(41, 24), nn.Tanh())
        self.score = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)
        if kind == DIRECT:
            self.level = nn.Linear(16, 1)
            nn.init.zeros_(self.level.weight)
            nn.init.zeros_(self.level.bias)

    def forward(self, context, moves, gap):
        state = self.board(context.clamp(-6, 6))
        actions = self.move(moves.clamp(-6, 6))
        summary = actions.mean(1, keepdim=True).expand_as(actions)
        public = state.unsqueeze(1).expand(-1, actions.shape[1], -1)
        correction = self.score(torch.cat((public, actions, summary), dim=-1)).squeeze(-1)
        relative = correction - correction[:, :1]
        if self.kind == DIRECT:
            return self.level(state) + 4 * gap + relative
        return search_log_prior(gap) + relative


def search_log_prior(gap):
    # Some tied search preferences include extra tie-break terms. Anchor the prior at its played move.
    offsets = torch.cat((torch.zeros_like(gap[:, :1]), gap[:, 1:].clamp(max=0) - 0.01), dim=1)
    return F.log_softmax(offsets / 0.08, dim=1)


@dataclass
class Menus:
    rows: list
    board: np.ndarray
    context: torch.Tensor
    moves: torch.Tensor
    gap: torch.Tensor
    target: torch.Tensor
    own: np.ndarray
    foe: np.ndarray

    def inputs(self, ids):
        return self.context[ids], self.moves[ids], self.gap[ids]


def load_menus():
    rows = data.read(parent.OUT / "inputs.json")["training"]
    rows = sorted(rows, key=lambda r: r["index"])
    board, contexts, actions, gaps, targets = [], [], [], [], []
    with parent.training.locations():
        for i, r in enumerate(rows):
            b = data.load_gzip(full.boardpath(r["index"]))
            assert b["row"] == r
            outcomes = full.outcomes(b)
            seen = set()
            for m, q in zip(b["menus"], outcomes, strict=True):
                orders = tuple(tuple(a) for a in m["actions"])
                if not m["safe"] or orders in seen:
                    continue
                seen.add(orders)
                assert len(set(orders)) == len(q) == 8
                board.append(i)
                contexts.append(b["x"])
                actions.append(m["x"])
                gaps.append(m["gap"])
                targets.append(q)
    assert len(rows) == len(set(board)) == 374
    tensors = [torch.tensor(np.stack(x), dtype=torch.float32) for x in (contexts, actions, gaps, targets)]
    assert all(torch.isfinite(x).all() for x in tensors)
    return Menus(rows, np.asarray(board), *tensors,
                 np.asarray([r["own"] for r in rows]), np.asarray([r["foe"] for r in rows]))


def board_weights(menus, ids, replicate):
    selected = set(menus.board[ids])
    weights = np.zeros(len(menus.rows))
    rng = np.random.default_rng(611003 + replicate)
    mixture = data.read(league.OUT / "weights.json")["weights"]
    for op, mass in mixture.items():
        members = sorted(i for i in selected if menus.rows[i]["op"] == op)
        for seed in data.SEEDS:
            cell = [i for i in members if menus.rows[i]["seed"] == seed]
            sampled = cell if replicate == 0 else rng.choice(cell, size=len(cell), replace=True)
            for i in sampled:
                weights[i] += mass / len(members)
    menu_count = np.bincount(menus.board, minlength=len(weights))
    values = (weights / menu_count)[menus.board[ids]]
    return torch.tensor(values / values.sum(), dtype=torch.float32)


def fit_one(menus, ids, kind, target, replicate=0):
    torch.manual_seed(895274 if kind == DIRECT else 473193)
    model = MoveNetwork(kind)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    context, moves, gap = menus.inputs(ids)
    weights = board_weights(menus, ids, replicate)
    label = target[ids]
    log_prior = search_log_prior(gap)
    advantage = label - label[:, :1]
    for _ in range(STEPS):
        logits = model(context, moves, gap)
        if kind == DIRECT:
            prob = logits.sigmoid()
            error = prob - label
            centered = error - error.mean(1, keepdim=True)
            loss = F.binary_cross_entropy_with_logits(logits, label, reduction="none").mean(1)
            loss = loss + centered.square().mean(1)
        else:
            log_policy = F.log_softmax(logits, dim=1)
            loss = (log_policy.exp() * (TEMPERATURE * (log_policy - log_prior) - advantage)).sum(1)
        optimizer.zero_grad()
        (weights * loss).sum().backward()
        optimizer.step()
    return model.eval()


def crossfit_rewards(menus):
    rng = np.random.default_rng(624053)
    folds = np.empty(len(menus.rows), dtype=int)
    for op in league.OPPONENTS:
        for seed in data.SEEDS:
            group = [i for i, r in enumerate(menus.rows) if r["op"] == op and r["seed"] == seed]
            shuffled = rng.permutation(group)
            folds[shuffled] = (np.arange(len(group)) + rng.integers(8)) % 8
    predictions = torch.full_like(menus.target, torch.nan)
    fold_records = []
    for fold in range(8):
        held = folds == fold
        excluded = np.union1d(menus.own[held], menus.foe[held])
        train = ~(np.isin(menus.own, excluded) | np.isin(menus.foe, excluded))
        assert not np.any(held & train)
        eligible = np.flatnonzero(train[menus.board])
        test = np.flatnonzero(held[menus.board])
        model = fit_one(menus, eligible, DIRECT, menus.target)
        with torch.no_grad():
            predictions[test] = model(*menus.inputs(test)).sigmoid()
        fold_records.append(dict(held=[menus.rows[i]["index"] for i in np.flatnonzero(held)],
                                 fit=[menus.rows[i]["index"] for i in np.flatnonzero(train)]))
    assert torch.isfinite(predictions).all()
    return predictions, fold_records


def lock():
    files = [Path(__file__), OUT / "protocol.md", parent.OUT / "inputs.json",
             parent.OUT / "fit-lock.json", parent.OUT / "labels/verified.json",
             parent.OUT / (parent.IND + ".json"), Path(full.__file__), league.OUT / "weights.json"]
    files.append(Path(__file__).with_name("eval_mb_neural_move_critic.py"))
    league.write_locked(OUT / "lock.json", study.h.j.manifest(files))
    verified = data.read(parent.OUT / "fit-lock.json")
    assert all(league.v1.filehash(data.ROOT / name) == digest for name, digest in verified.items())


def fit():
    lock()
    menus = load_menus()
    ids = np.arange(len(menus.board))
    rewards, folds = crossfit_rewards(menus)
    weights = board_weights(menus, ids, 0)
    predictions = rewards - rewards.mean(1, keepdim=True)
    actual = menus.target - menus.target.mean(1, keepdim=True)
    centered_mse = ((predictions - actual).square().mean(1) * weights).sum()
    zero_mse = (actual.square().mean(1) * weights).sum()
    saved = {}
    for kind, labels in ((DIRECT, menus.target), (POLICY, rewards)):
        saved[kind] = [fit_one(menus, ids, kind, labels, j).state_dict() for j in range(REPLICAS + 1)]
        print("fitted", kind, flush=True)
    model = MoveNetwork(DIRECT)
    model.load_state_dict(saved[DIRECT][0])
    with torch.no_grad():
        x, a, g = menus.inputs(ids[:4])
        order = [0, 5, 4, 3, 1, 6, 7, 2]
        torch.testing.assert_close(model(x, a[:, order], g[:, order]), model(x, a, g)[:, order])
    tmp = CHECKPOINT.with_suffix(".partial")
    torch.save(saved, tmp)
    tmp.replace(CHECKPOINT)
    league.write_locked(OUT / "training.json", dict(
        boards=len(menus.rows), menus=len(ids), distinct_outcomes=10761, folds=folds,
        critic_parameters=sum(p.numel() for p in model.parameters()),
        policy_parameters=sum(p.numel() for p in MoveNetwork(POLICY).parameters()),
        held_centered_rmse=float(centered_mse.sqrt()), state_only_centered_rmse=float(zero_mse.sqrt()),
        source_lock=league.v1.filehash(OUT / "lock.json"), checkpoint_sha256=league.v1.filehash(CHECKPOINT)))


@lru_cache(maxsize=2)
def networks(kind):
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)[kind]
    models = []
    with torch.random.fork_rng(devices=[]):
        for weights in state:
            model = MoveNetwork(kind)
            model.load_state_dict(weights)
            models.append(model.eval())
    return models


@torch.no_grad()
def choose(models, kind, context, menu):
    if not menu["safe"]:
        return 0
    inputs = [torch.as_tensor(v, dtype=torch.float32).unsqueeze(0)
              for v in (context, menu["x"], menu["gap"])]
    logits = torch.cat([network(*inputs) for network in models], dim=0)
    scores = logits.sigmoid() if kind == DIRECT else TEMPERATURE * logits
    margins = scores - scores[:, :1]
    conservative = margins[0] - margins[1:].std(0)
    pick = int(conservative.argmax())
    return pick if conservative[pick] > 0.01 else 0


if __name__ == "__main__":
    data.init()
    torch.set_num_threads(1)
    fit()

