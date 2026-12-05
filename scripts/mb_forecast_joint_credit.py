"""Connect each proposed allied pair to forecast incoming attacks, targets and protection."""
import argparse
import functools
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_residual_reply_data as audit
import train_mb_joint_payoff as tactics

net, exp, data, league, inc = audit.net, audit.exp, audit.data, audit.league, audit.inc
NAME = "sketch5-mb-forecast-joint-credit"
RUN, OUT = data.ROOT / "runs" / NAME, data.ROOT / "results" / NAME
ARMS = ("maskedjointcredit", "neuraljointcredit", "legaljointcredit")
C = exp.CLASSES


def move_features(command):
    # poke-env emits "move 1" for the mandatory recharge after a move such as Hyper Beam.
    if command.strip() in ("move 1","move recharge"):
        return tactics.move_features("pass")
    return tactics.move_features(command)


def forecast_features(sheet, q):
    # Expected targeting by each opponent, including spread attacks and the option to switch.
    attack = np.zeros((2, C, 2))
    guard = np.zeros((2, C))
    switch = np.zeros((2, C))
    redirect = np.zeros((2, C))
    for j, mon in enumerate(sheet):
        if mon is None:
            continue
        switch[j, 0] = 1.
        for i, (name, _) in enumerate(mon[1]):
            flags, _ = move_features("move " + name)
            for target in range(5):
                k = 1+5*i+target
                guard[j,k], redirect[j,k] = flags[1], flags[2]
                for team_slot in range(2):
                    attack[j,k,team_slot] = flags[0] * float(bool(flags[7]) or target == team_slot+1)
    marginal = np.stack([q.sum(1), q.sum(0)])
    incoming = np.einsum("jc,jci->i", marginal, attack)
    double = np.einsum("ab,ai,bi->i", q, attack[0], attack[1])
    return incoming, double, (guard*marginal).sum(1), (switch*marginal).sum(1), (redirect*marginal).sum()


def design(orders, threat):
    incoming, double, protection, switch_out, redirect = threat
    rows = []
    for order in orders:
        parts = [move_features(p) for p in order.split(",")]
        flags = np.stack([p[0] for p in parts])
        attacks, guards, _, fake, speed, _, switches, spreads, _, _ = flags.T
        targets = np.array([p[1] for p in parts])
        hits = np.stack([attacks*((targets == k+1) | (spreads > 0)) for k in (0,1)],axis=1)
        overlap = hits[0]*hits[1]
        cover = guards+switches
        public = [*flags.sum(0), overlap.sum(), guards[0]*attacks[1]+guards[1]*attacks[0],
                  speed[0]*attacks[1]+speed[1]*attacks[0], float(attacks.prod()), cover.prod()]
        conditioned = [guards@incoming, guards@double, switches@incoming, switches@double,
                       attacks@incoming, fake@incoming, speed@incoming, spreads@incoming,
                       hits.sum(0)@protection, overlap@protection, hits.sum(0)@switch_out,
                       overlap@switch_out, redirect*overlap.sum(), redirect*sum(attacks*(1-spreads))]
        rows.append(public+conditioned)
    return np.asarray(rows, dtype=np.float32)


def observations(seed, raw, info, sheet, record, orders):
    if record is None or not record[0] or record[3] < 2:
        return None
    worlds = np.zeros((len(record[0]), C*C+1))
    for j, world in enumerate(record[0]):
        for k, p in world:
            worlds[j,int(k)] = p
    np.testing.assert_allclose(worlds.sum(1),1.,atol=1e-6)
    actual = worlds.mean(0)[:-1].reshape(C,C)
    b = net.batch(net.boards(seed,[raw["observation"][0].numpy()],[info]),False)
    network = net.frozen(seed,exp.ARMS[1],0)
    learned, _ = network.forecast(b,network.encode(b))
    probs = (np.zeros_like(actual), learned[0].exp().numpy(), actual)
    return {a:design(orders,forecast_features(sheet,q)) for a,q in zip(ARMS,probs,strict=True)}


def policy(seed, own, foe, choose):
    with patch.object(data,"service",audit.service):
        parent = data.policy(seed,own,foe,inc.ev.gate.fitted(seed),collect=True)
    @torch.no_grad()
    def act(match, view, raw):
        info, sheet = exp.information(match)
        previous = exp.actor.ei.public_beliefs
        def beliefs(*args, **kwargs):
            return [dict(x,replyResidual=dict(sheet=sheet,audit=True)) for x in previous(*args,**kwargs)]
        def select(*args):
            res = data.ORIGINAL_PLANNER(*args)
            if res["ids"] is None:
                return res
            pairs = res["pairs"][list(res["ids"])].tolist()
            orders = [league.text_choice(view, pair).removeprefix("/choose ") for pair in pairs]
            X = observations(seed,raw,info,sheet,audit.service().last,orders)
            return choose(res,pairs,orders,X)
        with patch.object(exp.actor.ei,"public_beliefs",beliefs), patch.object(league,"plan",select):
            return parent(match,view,raw)
    return act


def rootfile(i):
    return RUN / "roots" / f"{i}.pkl.gz"


def score(res):
    return np.asarray(res["values"]) + res["gap"]


@torch.no_grad()
def root(i):
    if rootfile(i).exists():
        return
    r = exp.actor.study.root(i)
    m = data.Match(independent=True)
    league.league_opponent(m,r["op"],r["own"],r["foe"])
    collected = {}
    try:
        for key, board in r["boards"].items():
            m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
            assert (m.lineup,m.opponent.lineup) == (r["lineup"],r["opp_lineup"])
            for step in board["prefix"]:
                m.battle.step(step["choices"])
            assert exp.actor.study.cross.replay.observation(m) == board["digest"]
            def capture(res,pairs,orders,X):
                idx = [pairs.index(x) for x in board["actions"]]
                assert [orders[k] for k in idx] == board["orders"] and res["action"] == board["original"]
                np.testing.assert_allclose(score(res)[idx],board["scores"],atol=1e-6)
                collected[key] = None if X is None else {a:x[idx] for a,x in X.items()}
                return res
            choose = policy(r["seed"],r["own"],r["foe"],capture)
            choose(m,m.view,data.batch_obs(m.obs()))
            assert key in collected
    finally:
        m.battle.close()
    data.save_gzip(rootfile(i),collected)


def lock():
    paths = [Path(__file__), OUT/"protocol.md", exp.OUT/"inputs.json", exp.actor.study.OUT/"matrix.json",
             exp.actor.breadth.base.source.OUT/"natural.json", audit.OUT/"inputs.json",
             data.ROOT/"scripts/train_mb_forecast_joint_credit.py", data.ROOT/"scripts/eval_mb_forecast_joint_credit.py"]
    league.write_locked(OUT/"inputs.json",dict(matrix=exp.inputs()["matrix"],forecast_fixtures=exp.inputs()["forecast_fixtures"],
                        branch_fixtures=data.read(exp.actor.study.OUT/"matrix.json"),
                        hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in paths}))


if __name__ == "__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("roots","lock"));p.add_argument("--jobs",type=int,default=18)
    a=p.parse_args();data.init()
    if a.stage=="lock":
        lock()
    else:
        exp.pool(root,[r["index"] for r in data.read(exp.actor.study.OUT/"matrix.json") if r["boards"] and not rootfile(r["index"]).exists()],a.jobs)

