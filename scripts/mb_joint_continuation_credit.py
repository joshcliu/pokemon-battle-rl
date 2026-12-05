"""Test the off-policy mismatch in conditional counterfactual terminal labels."""
import argparse
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np

import mb_joint_selector_menu as menu

p, data, league, s = menu.p, menu.data, menu.league, menu.s
NAME = "sketch5-mb-joint-continuation-credit"
OUT, RUN = data.ROOT/"results"/NAME, data.ROOT/"runs"/NAME


def lock():
    spec = data.read(menu.OUT/"inputs.json")
    refs = [Path(__file__), OUT/"protocol.md", menu.OUT/"inputs.json", Path(menu.__file__),
            *[menu.rootfile(r["index"]) for r in spec["fixtures"]]]
    league.write_locked(OUT/"inputs.json", dict(fixtures=spec["fixtures"],
        hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs}))


def path(i, d):
    return RUN/"draws"/f"{i}-{d}.json"


class GreedyContinuation:
    def __init__(self, seed, mode, update, own, foe, audit):
        assert mode == p.pilot.old.BRANCH and update == 0
        self.policy = p.policy(seed, p.DEEP, own, foe, audit)

    def act(self, match, view, obs):
        return self.policy(match, view, obs), None


def collect(job):
    with (patch.object(p, "source_board", menu.board_for_draw), patch.object(p, "drawpath", path),
          patch.object(p.pilot.old, "Player", GreedyContinuation)):
        p.run_draw(job)


def run(jobs):
    fixtures = data.read(OUT/"inputs.json")["fixtures"]
    tasks = [(r, d) for r in fixtures for d in menu.DRAWS if not path(r["index"], d).exists()]
    rng = np.random.default_rng(856310)
    s.old.exp.pool(collect, [tasks[j] for j in rng.permutation(len(tasks))], jobs)


def scores(raw):
    x = np.array([r["scores"] for r in raw])
    return np.stack([x[:,0,0], x[:,0,1], x[:,1,1], x[:,2,1]], axis=1)


def report():
    assert (RUN/"draws.status").read_text().strip() == (menu.RUN/"draws.status").read_text().strip() == "0"
    spec = data.read(OUT/"inputs.json")
    assert all(league.v1.filehash(data.ROOT/k) == h for k, h in spec["hashes"].items())
    rows = []
    for r in spec["fixtures"]:
        i = r["index"]
        root = data.read(menu.rootfile(i))
        records = [[data.read(f(i, d)) for d in menu.DRAWS] for f in (menu.drawpath, path)]
        assert all(all(a[k] == b[k] for k in ("index", "draw", "digest", "games"))
                   and a["digest"] == root["digest"] for a, b in zip(*records, strict=True))
        q = np.array([scores(group) for group in records])
        a = root["actions"]
        actions = [a[0][0], a[0][1], a[1][1], a[2][1]]
        unique = [actions.index(list(move)) for move in dict.fromkeys(map(tuple, actions))]
        games = sum(rec["games"] for rec in records[1])
        assert games == 6*len(unique)
        changed = int((q[0][:,unique] != q[1][:,unique]).sum())
        split_values = []
        changed_orders = 0
        for train in combinations(range(6), 3):
            test = sorted(set(range(6))-set(train))
            learn = q[:,list(train),:].mean(axis=1)
            held = q[:,test,:].mean(axis=1)
            gain = np.zeros((2,2,2))
            for j, option in enumerate(([0,1], [0,1,2,3])):
                winners = [option[int(y[option].argmax())] for y in learn]
                changed_orders += int(j == 1 and actions[winners[0]] != actions[winners[1]])
                for t, order in enumerate(winners):
                    gain[j,t] = held[:,order]-held[:,0]
            split_values.append(gain)
        rows.append(dict(index=i, op=r["op"], seed=r["seed"], own=r["own"], foe=r["foe"],
                         lineup=r["lineup"], opp_lineup=r["opp_lineup"], sim=r["sim"],
                         changed=changed, games=games, changed_orders=changed_orders,
                         gains=np.mean(split_values, axis=0).tolist()))
    weights = data.read(league.OUT/"weights.json")["weights"]
    rng = np.random.default_rng(8471258)
    means = np.zeros((2,2,2))
    draws = np.zeros((16000,2,2,2))
    by = {}
    for op, w in weights.items():
        x = np.array([r["gains"] for r in rows if r["op"] == op])
        means += w*x.mean(axis=0)
        draws += w*x[rng.integers(len(x), size=(len(draws),len(x)))].mean(axis=1)
        by[op] = float(np.mean(x[:,1,1,1]-x[:,1,0,1]))
    def effect(point, replicates):
        return dict(delta=point, interval=np.quantile(replicates, [.025,.975]).tolist())
    primary = effect(means[1,1,1]-means[1,0,1], draws[:,1,1,1]-draws[:,1,0,1])
    gains = effect(means[1,1,1]-means[0,1,1],draws[:,1,1,1]-draws[:,0,1,1])
    league.write_locked(OUT/"comparison.json", dict(fixtures=rows, means=means.tolist(),
            by_opponent=by, matched_continuation=primary, expanded_under_greedy=gains))
    md = ["# Does the policy that finishes a training battle change which move looks best?", "",
          f"Changing from sampled to deployed greedy decisions after the forced first move changed {sum(r['changed'] for r in rows)} of {sum(r['games'] for r in rows):,} matched terminal outcomes. It changed the expanded-menu choice on {sum(r['changed_orders'] for r in rows)} of 1,600 board/split combinations. Those splits share outcomes and are averaged within each of the 80 training-roster boards.", "",
          "| Candidate moves | Continuation used to choose | Scored with sampled continuation | Scored with deployed greedy continuation |",
          "|---|---|---:|---:|"]
    for j, title in enumerate(("Narrow", "Expanded")):
        for t, source in enumerate(("Sampled", "Deployed greedy")):
            md.append(f"| {title} | {source} | {100*means[j,t,0]:+.2f} pp | {100*means[j,t,1]:+.2f} pp |")
    md += ["", f"Choosing using greedy-continuation labels changed the expanded-menu gain by **{menu.display(primary)} points** against choosing with sampled labels, scoring both on independent draws under the deployed greedy continuation. Under matched greedy continuation, the expanded menu changed estimated opportunity by {menu.display(gains)} points over the narrow menu.", "",
           "All estimates concern one changed decision. They compare future-outcome-assisted choices on the same root and carry no benchmark score. The emitted policy still has to learn that choice using only public inputs.", "",
           "[Exact boards and opponent effects](comparison.json) · [Protocol](protocol.md) · [Move-menu diagnostic](../"+menu.NAME+"/README.md)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("lock","draws","report"))
    parser.add_argument("--jobs", type=int, default=28)
    args = parser.parse_args()
    data.init()
    if args.stage == "lock":
        lock()
    elif args.stage == "draws":
        run(args.jobs)
    else:
        report()

