"""Couple the proposal and conditional move policies using native game outcomes."""
import argparse
import struct
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_executed_offer_distillation as architecture

old = architecture.parent
data, league, s = old.data, old.league, old.s
NAME = "sketch5-mb-coupled-executed-moves"
OUT, RUN = data.ROOT / "results" / NAME, data.ROOT / "runs" / NAME
BASE = old.BASE
SEPARATE, PROPOSE, CHOOSE, JOINT = ("separateexecutedheads", "coupledexecutedproposer",
                                     "coupledexecutedchooser", "coupledexecutedheads")
ARMS = BASE, SEPARATE, PROPOSE, CHOOSE, JOINT
KEEP = np.log(np.array([.7, .3], np.float32))
native = old.source.incumbent.study.parent


def lock():
    pool = data.read(old.OUT / "trajectories-sharedinitial-0.json")
    chosen = []
    for seed in data.SEEDS:
        for op in league.OPPONENTS:
            eligible = [r for r in pool if r["seed"] == seed and r["op"] == op and r["board"]]
            eligible.sort(key=lambda r: s.digest("coupled-executed-board", r["index"]))
            chosen.extend(eligible[:20 if op in league.OLD else 8])
    assert len({r["index"] for r in chosen}) == len(chosen)
    refs = [Path(__file__), OUT / "protocol.md", Path(old.__file__), architecture.OUT / "inputs.json",
            old.OUT / "inputs.json", old.OUT / "trajectories-sharedinitial-0.json"]
    league.write_locked(OUT / "inputs.json", dict(training=chosen, matrix=data.read(architecture.OUT / "inputs.json")["matrix"],
        hashes={str(p.relative_to(data.ROOT)): league.v1.filehash(p) for p in refs}))


def board_path(index):
    return RUN / "boards" / f"{index}.pkl.gz"


def target_path(index):
    return RUN / "targets" / f"{index}.json"


@lru_cache(maxsize=16)
def parameters(arm, seed):
    model = SEPARATE if arm == SEPARATE else JOINT
    d = data.read(OUT / "models" / f"{model}-{seed}.json")
    return np.array(d["proposal"], np.float32), np.array(d["chooser"], np.float32)


class Player:
    def __init__(self, seed, own, foe, arm, audit):
        self.seed, self.arm, self.audit = seed, arm, audit
        self.base = old.archived.prior.fallen.study.policy(seed, old.archived.BASE, own, foe, audit)
        self.params = None if arm == BASE else parameters(arm, seed)

    @torch.no_grad()
    def play(self, match, view, obs, force=None):
        log = {}
        baseline_plan = native.NATIVE_PLAN

        def capture(*args):
            result = baseline_plan(*args)
            if result["ids"] is not None:
                values = {tuple(result["pairs"][i].tolist()): float(v)
                          for i, v in zip(result["ids"], result["values"], strict=True)}
                log["values"] = values
            return result

        def propose(seed, raw, v, ordinary, pairs):
            original = old.source.ORIGINAL(seed, raw, v, ordinary, pairs)
            pool = old.source.pool(seed, raw, v, ordinary, pairs, original)
            if pool is None:
                return original
            ids, z = pool
            offers, x = old.options(seed, v, pairs, ids, z)
            j = 0 if self.arm in (BASE, CHOOSE) else int((old.LOG_PRIOR + x @ self.params[0]).argmax())
            if force is not None:
                j = force
            log.update(j=j, x=x, offered=pairs[offers[j]].tolist())
            return offers[j]

        with patch.object(native, "NATIVE_PLAN", capture), patch.object(s.old, "proposals", propose):
            action = np.asarray(self.base(match, view, obs)).tolist()
        if "j" not in log:
            return action, None
        fallback = tuple(action)
        values = log.get("values", {})
        choices = [tuple(a) for a in log["offered"] if tuple(a) != fallback and tuple(a) in values]
        alternate = fallback
        if choices and fallback in values:
            candidate = max(choices, key=values.get)
            if values[candidate] >= values[fallback] - .025:
                alternate = candidate
        phi = s.ei.mechanics(view, torch.tensor([fallback, alternate])).astype(np.float32).clip(-3, 3)
        gap = np.clip((values.get(alternate, 0.) - values.get(fallback, 0.)) * 10., -2., 2.)
        features = np.r_[phi[1] - phi[0], phi[1], gap, values.get(fallback, .5)-.5,
                         min(view.turn, 12)/6.-1., 1.].astype(np.float32)
        eligible = alternate != fallback
        self.audit["offers"] = self.audit.get("offers", 0) + 1
        self.audit["changes_available"] = self.audit.get("changes_available", 0) + int(eligible)
        self.audit["proposal_changes"] = self.audit.get("proposal_changes", 0) + int(log["j"] != 0)
        override = eligible and self.arm in (CHOOSE, JOINT, SEPARATE) and KEEP[1] + features @ self.params[1] > KEEP[0]
        self.audit["overrides"] = self.audit.get("overrides", 0) + int(override)
        return list(alternate if override else fallback), dict(p=log["x"], c=features, actions=[action, list(alternate)])


def restore(r):
    i = r["index"]
    if board_path(i).exists():
        return
    ep = data.load_gzip(old.episode_path(old.BRANCH, 0, i))
    board = ep["board"]
    m = data.Match(independent=True)
    try:
        league.league_opponent(m, r["op"], r["own"], r["foe"])
        m.reset(r["own"], r["foe"], r["sim"], r["seat"], preview="native")
        for turn in board["prefix"]:
            m.battle.step(turn["choices"])
        assert data.old.digest(m.obs()) == board["digest"]
        obs = data.batch_obs(m.obs())
        player = Player(r["seed"], r["own"], r["foe"], BASE, {})
        options = []
        for j in range(3):
            with torch.random.fork_rng(devices=[]):
                a, record = player.play(m, m.view, obs, j)
            assert record and a == board["actions"][j] and a == record["actions"][0]
            options.append(record)
        np.testing.assert_allclose(options[0]["p"], ep["frames"][board["frame"]]["x"], atol=1e-5, rtol=1e-6)
        data.save_gzip(board_path(i), dict(index=i, digest=board["digest"], p=options[0]["p"],
            c=np.stack([x["c"] for x in options]), actions=[x["actions"] for x in options]))
    finally:
        m.battle.close()


def endings(r):
    i = r["index"]
    if target_path(i).exists():
        return
    source = data.read(old.ends_path(0, i))
    ep = data.load_gzip(old.episode_path(old.BRANCH, 0, i))
    board = ep["board"]
    menus = data.load_gzip(board_path(i))
    assert source["digest"] == menus["digest"] == board["digest"]
    draws, extra = [], 0
    with patch.object(data.old.probe, "RUN", s.RUN):
        m = data.old.probe.branch_match.__wrapped__()
    try:
        m.opponent = s.players()[1]
        league.league_opponent(m, r["op"], r["own"], r["foe"])
        player = old.Player(r["seed"], old.BRANCH, 0, r["own"], r["foe"], {})
        for d in range(3):
            scores = {tuple(a): v for a, v in zip(board["actions"], source["scores"][d], strict=True)}
            key = s.digest("onpolicy-credit-ending", 0, i, board["frame"], d)
            seed = int.from_bytes(key[8:12], "little")
            for pair in menus["actions"]:
                for action in pair:
                    if tuple(action) in scores:
                        continue
                    m.reset(r["own"], r["foe"], r["sim"], r["seat"], preview="native")
                    assert (m.lineup, m.opponent.lineup) == (ep["lineup"], ep["opp_lineup"])
                    for t in board["prefix"]:
                        m.battle.step(t["choices"])
                    assert data.old.digest(m.obs()) == board["digest"]
                    m.requests = len(board["prefix"])
                    m.battle._call(dict(op="reseed", seed=list(struct.unpack("<4H", key[:8]))))
                    torch.manual_seed(seed)
                    m.opponent.generator.manual_seed(seed)
                    player.rng = np.random.default_rng(seed)
                    done, reward = m.step(action)
                    while not done:
                        done, reward = m.step(player.act(m, m.view, data.batch_obs(m.obs()))[0])
                    scores[tuple(action)] = (1 + reward) / 2
                    extra += 1
            draws.append([[scores[tuple(action)] for action in pair] for pair in menus["actions"]])
        league.write_locked(target_path(i), dict(index=i, digest=board["digest"], draws=draws, extra=extra))
    finally:
        m.battle.close()


def fit(seed):
    rows = [r for r in data.read(OUT / "inputs.json")["training"] if r["seed"] == seed]
    boards = [data.load_gzip(board_path(r["index"])) for r in rows]
    targets = [data.read(target_path(r["index"])) for r in rows]
    assert all(b["digest"] == t["digest"] for b, t in zip(boards, targets, strict=True))
    tensor = lambda values: torch.tensor(np.asarray(values), dtype=torch.float32)
    x = tensor([b["p"] for b in boards])
    c = tensor([b["c"] for b in boards])
    q = tensor([np.mean(t["draws"], axis=0) for t in targets])
    q = q - q[:, 0, 0].reshape(-1, 1, 1)
    can = tensor([[a != b for a, b in v["actions"]] for v in boards])
    weight = data.read(league.OUT / "weights.json")["weights"]
    w = tensor([weight[r["op"]] / sum(o["op"] == r["op"] for o in rows) for r in rows])
    p0, c0 = tensor(old.LOG_PRIOR), tensor(KEEP)
    for arm in (SEPARATE, JOINT):
        proposer = torch.zeros(x.shape[-1], requires_grad=True)
        chooser = torch.zeros(c.shape[-1], requires_grad=True)
        opt = torch.optim.Adam([proposer, chooser], lr=.015)
        for _ in range(24):
            lp = (p0 + x @ proposer).log_softmax(-1)
            logit = c @ chooser
            lc = (c0 + torch.stack([torch.zeros_like(logit), logit], -1)).log_softmax(-1)
            p, cond = lp.exp(), lc.exp()
            if arm == JOINT:
                value = (p[:, :, None] * cond * q).sum((1, 2))
            else:
                value = (p[:, :, None] * c0.exp() * q + p0.exp()[None, :, None] * cond * q).sum((1, 2))
            klp = (p * (lp-p0)).sum(-1)
            klc = (p0.exp() * can * (cond * (lc-c0)).sum(-1)).sum(-1)
            loss = (w * (-value + .20*(klp+klc))).sum() + .002*(proposer.square().sum()+chooser.square().sum())
            opt.zero_grad()
            loss.backward()
            opt.step()
        league.write_locked(OUT / "models" / f"{arm}-{seed}.json", dict(arm=arm, seed=seed, boards=len(rows),
            proposal=proposer.detach().tolist(), chooser=chooser.detach().tolist(),
            eligible=sum(sum(a!=b for a,b in board["actions"]) for board in boards), extra=sum(t["extra"] for t in targets)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("lock", "frames", "ends", "fit"))
    parser.add_argument("--jobs", type=int, default=24)
    args = parser.parse_args()
    data.init()
    if args.stage == "lock":
        lock()
    elif args.stage == "fit":
        for k in data.SEEDS:
            fit(k)
    else:
        rows = data.read(OUT / "inputs.json")["training"]
        worker, path = (restore, board_path) if args.stage == "frames" else (endings, target_path)
        s.old.exp.pool(worker, [r for r in rows if not path(r["index"]).exists()], args.jobs)
        assert all(path(r["index"]).exists() for r in rows)

