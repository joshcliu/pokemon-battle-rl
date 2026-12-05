"""Measure the native terminal value available across the complete two search menus."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import eval_mb_first_disagreement as primary

study, data, league = primary.study, primary.data, primary.league
NAME = "sketch5-mb-eight-order-opportunity"
OUT, RUN = data.ROOT/"results"/NAME, data.ROOT/"runs"/NAME
DRAWS = (140, 141, 142)


def lock():
    inventory = data.read(study.OUT/"training-rollins.json")
    refs = [Path(__file__), OUT/"protocol.md", study.OUT/"inputs.json", study.OUT/"training-rollins.json"]
    counts = Counter()
    rows = []
    for r in inventory:
        if r["disagreements"]:
            b = study.rollout(r["index"])["first"]
            a = [[tuple(v) for v in j] for j in b["actions"]]
            counts["eligible"] += 1
            counts["different_training_positions"] += int(r["frames"][0] != r["frames"][1])
            counts["different_proposals"] += int(b["offer_changed"])
            counts["at_least_three_moves"] += int(len(set(a[0]+a[1])) >= 3)
            counts["chooser_can_change_either"] += int(any(x != y for x, y in a))
            counts["chooser_can_change_both"] += int(all(x != y for x, y in a))
            counts["different_fallbacks"] += int(a[0][0] != a[1][0])
    for k in data.SEEDS:
        for op in league.OPPONENTS:
            bank = [r for r in inventory if r["disagreements"] and r["seed"] == k and r["op"] == op]
            want = 5 if op in league.OLD else 2
            assert len(bank) >= want
            rows.extend(sorted(bank, key=lambda r: study.s.digest("full-eight-draw-audit", r["index"]))[:want])
    assert len(rows) == 64
    refs.extend(study.recordpath(r["index"]) for r in rows)
    league.write_locked(OUT/"inputs.json", dict(rows=rows, counts=dict(counts), scheduled=len(inventory), hashes=study.h.j.manifest(refs)))


def menuspath(i):
    return RUN/"menus"/f"{i}.json"


def restore(r):
    i = r["index"]
    b = study.rollout(i)["first"]
    m = data.Match(independent=True)
    try:
        league.league_opponent(m, r["op"], r["own"], r["foe"])
        m.reset(r["own"], r["foe"], r["sim"], r["seat"], preview="native")
        assert (m.lineup, m.opponent.lineup) == (r["lineup"], r["opp_lineup"])
        for entry in b["prefix"]:
            m.battle.step(entry["choices"])
        assert m.battle.turn == b["turn"] and data.old.digest(m.obs()) == b["digest"]
        player = study.Player(r["seed"], r["own"], r["foe"], {})
        native = study.p.previous.native
        old = native.NATIVE_PLAN
        captured = []
        def wrapper(*args):
            z = old(*args)
            if z["ids"] is not None:
                ids = list(z["ids"])
                ranked = np.argsort(-np.asarray(z["values"]), kind="stable")
                captured.append([z["pairs"][ids[j]].tolist() for j in ranked])
            return z
        with patch.object(native, "NATIVE_PLAN", wrapper):
            left, right = player.routes(m, m.view, data.batch_obs(m.obs()))
        assert [left["actions"], right["actions"]] == b["actions"]
        assert len(captured) == 1+int(bool(left["alt"]))
        if len(captured) == 1:
            captured = captured*2
        assert all(len(menu) == 8 and len(set(map(tuple, menu))) == 8 for menu in captured)
        menus = [[list(a) for a in dict.fromkeys(map(tuple, [orig[0], *menu, orig[1]]))]
                 for menu, orig in zip(captured, b["actions"], strict=True)]
        league.write_locked(menuspath(i), dict(digest=b["digest"], frame=b["frame"], menus=menus,
                            original=b["actions"], matched=True, index=i))
    finally:
        m.battle.close()


def drawpath(i, d):
    return RUN/"expanded"/f"{i}-{d}.json"


def new_orders(packet):
    primary_orders = [tuple(a) for menu in packet["original"] for a in menu]
    all_orders = list(dict.fromkeys(tuple(a) for menu in packet["menus"] for a in menu))
    return [primary_orders[0], *[a for a in all_orders if a not in primary_orders]]


def draw(job):
    r, d = job
    i = r["index"]
    b = study.rollout(i)["first"]
    order = new_orders(data.read(menuspath(i)))
    with (patch.object(study.p, "source_board", lambda _: dict(b, actions=[[list(a) for a in order]])),
          patch.object(study.p, "drawpath", drawpath),
          patch.object(study.p.pilot.old, "Player", study.m.Incumbent)):
        study.p.run_draw((r, d))


def groups(q):
    narrow = list(dict.fromkeys(tuple(a) for menu in q["original"] for a in menu))
    left, right = [[tuple(a) for a in menu] for menu in q["menus"]]
    both = list(dict.fromkeys(left+right))
    return [[a for a in both if a in narrow], left, both, narrow]


def report():
    assert all((RUN/(key+".status")).read_text().strip() == "0" for key in ("lock", "menus", "draws"))
    locked = data.read(OUT/"inputs.json")
    assert all(league.v1.filehash(data.ROOT/f) == h for f, h in locked["hashes"].items())
    rows = []
    extra = repeats = 0
    for r in locked["rows"]:
        i = r["index"]
        packet = data.read(menuspath(i))
        orders = new_orders(packet)
        subsets = groups(packet)
        targets = []
        for d in DRAWS:
            base = data.read(study.endpoint(i, packet["frame"], d))
            added = data.read(drawpath(i, d))
            assert (base["digest"], added["digest"]) == (packet["digest"], packet["digest"])
            vals = {tuple(a): y for menu, scores in zip(packet["original"], base["scores"], strict=True)
                    for a, y in zip(menu, scores, strict=True)}
            for a, y in zip(orders, added["scores"][0], strict=True):
                if a in vals:
                    assert vals[a] == y
                    repeats += 1
                else:
                    extra += 1
                vals[a] = y
            assert set(vals) == set(subsets[2])
            targets.append(vals)
        effects, picked = [], []
        base = tuple(packet["original"][0][0])
        for subset in subsets:
            outcomes, moves = [], []
            for test in range(len(DRAWS)):
                selected = max(subset, key=lambda a: sum(x[a] for j, x in enumerate(targets) if j != test))
                outcomes.append(targets[test][selected]-targets[test][base])
                moves.append(list(selected))
            effects.append(np.mean(outcomes))
            picked.append(moves)
        rows.append(dict(**r, gains=effects, chosen=picked, widths=list(map(len, subsets))))
    assert repeats == len(rows)*len(DRAWS)
    weights = data.read(league.OUT/"weights.json")["weights"]
    point = np.zeros(7)
    boot = np.zeros((16000, 7))
    rng = np.random.default_rng(4238159)
    for op, w in weights.items():
        for k in data.SEEDS:
            x = np.array([r["gains"] for r in rows if r["op"] == op and r["seed"] == k])
            x = np.column_stack((x, x[:, 2]-x[:, 0], x[:, 1]-x[:, 0], x[:, 2]-x[:, 1]))
            point += w*x.mean(0)/len(data.SEEDS)
            boot += w*x[rng.integers(len(x), size=(len(boot), len(x)))].mean(1)/len(data.SEEDS)
    est = [dict(delta=v, interval=np.quantile(boot[:, j], [.025, .975]).tolist()) for j, v in enumerate(point)]
    display = primary.ev.display
    counts = locked["counts"]
    widths = np.asarray([r["widths"] for r in rows])
    league.write_locked(OUT/"verified.json", dict(estimates=est, parity=repeats, extra_endings=extra, rows=rows))
    md = ["# How much value is available in the complete search menus?", "",
          f"Of {locked['scheduled']:,} training games, {counts['eligible']} had a first disagreement. Only {counts['at_least_three_moves']} such positions supplied three or more distinct actions through the four override routes. The frozen chooser could change the physical action on at least one menu in {counts['chooser_can_change_either']} positions.", "",
          f"The independent-draw diagnostic covered {len(rows)} training-roster disagreements sampled within seed and opponent. We restored both original menu decisions on each board and verified {repeats} reference endings under identical randomness. Expanded coverage required {extra:,} new terminal endings plus those parity replays. Each choice uses two paired draws per available physical move and is scored on the unused draw.", "",
          "| Orders available to rollout selection | Mean distinct orders | Gain over original fallback, percentage points [95%] |",
          "|---|---:|---:|"]
    for j, name in enumerate(("Original four paths, search tie order", "Complete incumbent menu", "Both complete menus", "Original four paths, original tie order")):
        md.append(f"| {name} | {widths[:,j].mean():.2f} | {display(est[j])} |")
    md += ["", f"The complete incumbent menu changed the gain by {display(est[5])} points over the narrow routes. Adding the second full menu changed it by {display(est[6])} points over the incumbent menu. The two full menus together changed it by {display(est[4])} points over the narrow routes.", "",
           "These gains condition on a first disagreement and measure a single intervention with frozen continuation. The evaluator uses rollout labels even for the test-time choice. A deployable policy must learn those choices from public inputs and play a full game.", "",
           "[Diagnostic protocol](protocol.md) · [Exact sampled rosters and submitted fours](inputs.json) · [All measured gains](verified.json) · [Full roster names](../"+study.NAME+"/teams.md)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("lock", "menus", "draws", "report"))
    ap.add_argument("--jobs", type=int, default=32)
    a = ap.parse_args()
    data.init()
    if a.stage == "lock":
        lock()
    elif a.stage == "report":
        report()
    else:
        rows = data.read(OUT/"inputs.json")["rows"]
        if a.stage == "menus":
            todo = [r for r in rows if not menuspath(r["index"]).exists()]
            study.s.old.exp.pool(restore, todo, a.jobs)
        else:
            todo = [(r, d) for r in rows for d in DRAWS if not drawpath(r["index"], d).exists()]
            rng = np.random.default_rng(5328174)
            study.s.old.exp.pool(draw, [todo[j] for j in rng.permutation(len(todo))], a.jobs)

