"""Fit coordinated public residual heads on paired outcomes for every searched move."""
import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

import mb_eight_order_opportunity as wide

primary, study, data, league = wide.primary, wide.study, wide.data, wide.league
NAME = "sketch5-mb-full-menu-credit"
OUT, RUN = data.ROOT/"results"/NAME, data.ROOT/"runs"/NAME
BASE, CHOOSER, INDEPENDENT, JOINT = study.BASE, "allorderschooser", "allordersseparate", "allordersjoint"
ARMS = (BASE, CHOOSER, INDEPENDENT, JOINT)
TITLES = ("Ordinary search", "All-order chooser on original menu", "Independent proposer and chooser", "Proposer trained on chooser returns")


def lock():
    cfg = data.read(wide.OUT/"inputs.json")
    paths = [OUT/"protocol.md", Path(__file__), wide.OUT/"inputs.json", study.OUT/"inputs.json"]
    league.write_locked(OUT/"inputs.json", dict(training=cfg["rows"], matrix=data.read(study.OUT/"inputs.json")["matrix"],
                        hashes=study.h.j.manifest(paths)))


def search(player, seed, m, view, raw, proposed):
    captured = []
    native = study.p.previous.native
    old = native.NATIVE_PLAN
    def wrapper(*args):
        result = old(*args)
        if result["ids"] is not None:
            ids = list(result["ids"])
            if len(ids) == 8:
                captured.append(([result["pairs"][i].tolist() for i in ids],
                                 np.asarray(result["values"]), np.asarray(result["gap"])))
        return result
    with patch.object(native, "NATIVE_PLAN", wrapper):
        rec = player.menu(m, view, raw, proposed)
    fallback = rec["actions"][0]
    if len(captured) != 1 or rec["proposal"] is None or fallback not in captured[0][0]:
        return rec, dict(actions=[fallback], safe=False)
    orders, value, prior = captured[0]
    default = orders.index(fallback)
    indices = [default, *[int(j) for j in np.argsort(-value, kind="stable") if j != default]]
    orders = [orders[i] for i in indices]
    dv = value[indices]-value[default]
    dp = prior[indices]-prior[default]
    actor = study.s.actor
    frame = actor.frame(seed, {k: t[0].numpy() for k, t in raw.items()}, view, only=orders)
    with torch.no_grad():
        logit = actor.frozen(seed, study.s.original.fit.TARGET, actor.UPDATES)([frame])[0][0].numpy()
    dl = np.clip(logit-logit[0], -5, 5)/3
    phi = study.s.ei.mechanics(view, torch.tensor(orders)).astype(np.float32).clip(-3, 3)
    phi -= phi[:1].copy()
    left, right = (np.asarray(orders) != np.asarray(fallback)).T
    turn = min(view.turn, 12)/6-1.
    x = np.column_stack((phi, phi*turn, dv, dp, dl, dv*turn, dl*turn, left, right, left & right,
                         np.any(np.asarray(orders) != fallback, axis=1))).astype(np.float32)
    assert np.all(x[0] == 0)
    return rec, dict(actions=orders, x=x, gap=dv, safe=True)


def boardpath(i):
    return RUN/"boards"/f"{i}.pkl.gz"


def features(r):
    i = r["index"]
    b = study.rollout(i)["first"]
    expected = data.read(wide.menuspath(i))
    m = data.Match(independent=True)
    try:
        league.league_opponent(m, r["op"], r["own"], r["foe"])
        m.reset(r["own"], r["foe"], r["sim"], r["seat"], preview="native")
        assert (m.lineup, m.opponent.lineup) == (r["lineup"], r["opp_lineup"])
        for turn in b["prefix"]:
            m.battle.step(turn["choices"])
        assert data.old.digest(m.obs()) == b["digest"]
        player = study.Player(r["seed"], r["own"], r["foe"], {})
        raw = data.batch_obs(m.obs())
        state = torch.get_rng_state()
        a, first = search(player, r["seed"], m, m.view, raw, lambda _: False)
        if a["alt"]:
            with torch.random.fork_rng(devices=[]):
                torch.set_rng_state(state)
                z, other = search(player, r["seed"], m, m.view, raw, lambda _: True)
        else:
            z, other = a, first
        assert [a["actions"], z["actions"]] == b["actions"]
        for menu, old in zip((first, other), expected["menus"], strict=True):
            assert menu["actions"] == old or (not menu["safe"] and menu["actions"] == [old[0]])
        data.save_gzip(boardpath(i), dict(row=r, digest=b["digest"], x=a["proposal"], alternate=bool(a["alt"]),
                       menus=[first, other]))
    finally:
        m.battle.close()


def outcomes(b):
    r = b["row"]
    i = r["index"]
    menu = data.read(wide.menuspath(i))
    values = defaultdict(list)
    for d in wide.DRAWS:
        a = data.read(study.endpoint(i, menu["frame"], d))
        z = data.read(wide.drawpath(i, d))
        assert a["digest"] == z["digest"] == b["digest"]
        v = {tuple(act): score for acts, scores in zip(menu["original"], a["scores"], strict=True)
             for act, score in zip(acts, scores, strict=True)}
        for act, score in zip(wide.new_orders(menu), z["scores"][0], strict=True):
            assert v.setdefault(act, score) == score
        for act, score in v.items():
            values[act].append(score)
    return [np.array([np.mean(values[tuple(a)]) for a in m["actions"]]) for m in b["menus"]]


def moments(x, y, weight):
    return (x.T*weight)@x, x.T@(weight*y)


def estimate(bank, ids, width):
    keys = [i for i in ids if i in bank]
    if not keys:
        return np.zeros((17, width))
    groups = defaultdict(list)
    for i in keys:
        r, _, _ = bank[i]
        groups[r["op"], r["seed"]].append(i)
    weights = data.read(league.OUT/"weights.json")["weights"]
    totals = defaultdict(int)
    for (op, _), members in groups.items():
        totals[op] += len(members)
    rng = np.random.default_rng(761035)
    models = []
    for sample in range(17):
        xx = np.zeros((width, width))
        xy = np.zeros(width)
        for (op, _), members in groups.items():
            chosen = members if sample == 0 else rng.choice(members, size=len(members))
            mass = weights[op]/totals[op]
            for i in chosen:
                xx += mass*bank[i][1]
                xy += mass*bank[i][2]
        models.append(np.linalg.solve(xx+np.diag(np.maximum(np.diag(xx), 1e-6)), xy))
    return np.array(models)


def chooser_pick(menu, theta):
    if not menu["safe"]:
        return 0
    z = menu["gap"]+theta@menu["x"].T
    safe = z[0]-z[1:].std(0, ddof=1)
    pick = int(safe.argmax())
    return pick if safe[pick] > .01 else 0


def proposer_pick(b, theta):
    if not b["alternate"]:
        return 0
    z = theta@b["x"]
    return int(z[0]-z[1:].std(ddof=1) > .01)


def train():
    rows = data.read(OUT/"inputs.json")["training"]
    files = [OUT/"inputs.json", wide.OUT/"verified.json"]
    boards = {}
    choosers = {}
    independent = {}
    for r in rows:
        i = r["index"]
        b = data.load_gzip(boardpath(i))
        files.append(boardpath(i))
        assert r == b["row"]
        q = outcomes(b)
        for d in wide.DRAWS:
            files.extend((wide.drawpath(i, d), study.endpoint(i, study.rollout(i)["first"]["frame"], d)))
        b["q"] = q
        boards[i] = b
        unique = []
        for j, menu in enumerate(b["menus"]):
            if menu["safe"] and not any(b["menus"][k]["actions"] == menu["actions"] for k in unique):
                unique.append(j)
        if unique:
            matrices = []
            for j in unique:
                m = b["menus"][j]
                x = m["x"][1:].astype(float)
                y = q[j][1:] - q[j][0] - m["gap"][1:]
                matrices.append(moments(x, y, np.full(len(x), 1/len(x))))
            choosers[i] = (r, np.mean([v[0] for v in matrices], axis=0), np.mean([v[1] for v in matrices], axis=0))
        if b["alternate"]:
            x = b["x"][None].astype(float)
            independent[i] = (r, *moments(x, np.array([q[1][0]-q[0][0]]), np.ones(1)))
    league.write_locked(OUT/"fit-lock.json", study.h.j.manifest(files))
    width = next(iter(choosers.values()))[1].shape[0]
    proposer_width = len(next(iter(boards.values()))["x"])
    ids = tuple(boards)
    folds = {}
    for k in data.SEEDS:
        for op in league.OPPONENTS:
            cell = sorted((i for i in ids if boards[i]["row"]["op"] == op and boards[i]["row"]["seed"] == k),
                          key=lambda i: study.s.digest("all-orders-inner-fold", i))
            # Spread tiny opponent-by-seed cells across the four folds.
            offset = int.from_bytes(study.s.digest("all-orders-fold-start", k, op)[:2], "little")%4
            for j, i in enumerate(cell):
                folds[i] = (offset+j)%4

    def fit_subset(indices):
        chooser = estimate(choosers, indices, width)
        direct = estimate(independent, indices, proposer_width)
        coupling = {}
        changed = 0
        for fold in range(4):
            other = estimate(choosers, [i for i in indices if folds[i] != fold], width)
            for i in indices:
                b = boards[i]
                if folds[i] != fold or not b["alternate"]:
                    continue
                a, z = [chooser_pick(menu, other) for menu in b["menus"]]
                q = b["q"]
                delta = q[1][z] - q[0][a]
                changed += int(abs(delta-(q[1][0]-q[0][0])) > 1e-12)
                coupling[i] = (b["row"], *moments(b["x"][None].astype(float), np.array([delta]), np.ones(1)))
        joint = estimate(coupling, indices, proposer_width)
        return chooser, direct, joint, changed

    diagnostic = []
    for i in ids:
        b = boards[i]
        r = b["row"]
        pair = {r["own"], r["foe"]}
        keep = [k for k in ids if pair.isdisjoint((boards[k]["row"]["own"], boards[k]["row"]["foe"]))]
        chooser, direct, joint, _ = fit_subset(keep)
        j1, j2 = proposer_pick(b, direct), proposer_pick(b, joint)
        picks = [(0, 0), (0, chooser_pick(b["menus"][0], chooser)),
                 (j1, chooser_pick(b["menus"][j1], chooser)), (j2, chooser_pick(b["menus"][j2], chooser))]
        gains = [b["q"][j][k]-b["q"][0][0] for j, k in picks]
        diagnostic.append(dict(index=i, seed=r["seed"], op=r["op"], own=r["own"], foe=r["foe"],
                               kept=len(keep), gains=gains, picks=picks))
    chooser, direct, joint, changed = fit_subset(ids)
    for arm, proposer in zip(ARMS[1:], (np.zeros_like(direct), direct, joint), strict=True):
        league.write_locked(OUT/(arm+".json"), dict(chooser=chooser.tolist(), proposer=proposer.tolist()))
    weights = data.read(league.OUT/"weights.json")["weights"]
    boot = np.zeros((16000, 4))
    point = np.zeros(4)
    rng = np.random.default_rng(7013789)
    for (op, w) in weights.items():
        for k in data.SEEDS:
            x = np.array([r["gains"] for r in diagnostic if r["op"] == op and r["seed"] == k])
            point += w*x.mean(0)/len(data.SEEDS)
            boot += w*x[rng.integers(len(x), size=(len(boot), len(x)))].mean(1)/len(data.SEEDS)
    est = {a: dict(delta=point[j], interval=np.quantile(boot[:, j], [.025, .975]).tolist()) for j, a in enumerate(ARMS)}
    league.write_locked(OUT/"training.json", dict(boards=len(ids), chooser_boards=len(choosers), proposer_boards=len(independent),
                        changed_targets=changed, effects=est, rows=diagnostic))


@lru_cache(maxsize=3)
def heads(arm):
    ck = data.read(OUT/(arm+".json"))
    return np.asarray(ck["proposer"]), np.asarray(ck["chooser"])


def policy(seed, arm, own, foe, audit):
    if arm == BASE:
        return study.h.policy(seed, BASE, own, foe, audit)
    proposer, chooser = heads(arm)
    player = study.Player(seed, own, foe, audit)
    def act(m, view, raw):
        def route(x):
            return arm != CHOOSER and proposer_pick(dict(alternate=True, x=x), proposer)
        rec, menu = search(player, seed, m, view, raw, route)
        picked = chooser_pick(menu, chooser)
        for k, v in (("alternate_menu", rec["used"]), ("fitted_chooser", menu["safe"]), ("changed_move", picked != 0)):
            audit[k] = audit.get(k, 0)+int(v)
        return menu["actions"][picked]
    return act


def path(r, arm):
    if arm == BASE:
        return primary.path(r, arm)
    return RUN/"games"/arm/f"{r['index']}-{r['direction']}.json"


def game(job):
    runner = study.s.old.exp.games
    with patch.object(runner, "RUN", RUN), patch.object(runner, "policy", policy):
        runner.game(job)


def games(jobs):
    rows = data.read(OUT/"inputs.json")["matrix"]
    ck = [OUT/"training.json", OUT/"fit-lock.json", *[OUT/(arm+".json") for arm in ARMS[1:]]]
    league.write_locked(OUT/"games-lock.json", study.h.j.manifest(ck))
    tasks = [(r, a) for r in rows for a in ARMS[1:] if not path(r, a).exists()]
    rng = np.random.default_rng(657348)
    study.s.old.exp.pool(game, [tasks[i] for i in rng.permutation(len(tasks))], jobs)


def select():
    rows = []
    for r in data.read(OUT/"inputs.json")["matrix"]:
        g = [data.read(path(r, a)) for a in ARMS]
        assert all(all(x[k] == v for k, v in r.items()) and x["lineup"] == g[0]["lineup"]
                   and x["opp_lineup"] == g[0]["opp_lineup"] for x in g)
        rows.append(dict(**r, lineup=g[0]["lineup"], opp_lineup=g[0]["opp_lineup"],
                         scores=[x["score"] for x in g], digests=[x["digest"] for x in g], audits=[x["audit"] for x in g]))
    z = primary.ev.statistics(rows, ARMS, data.read(league.OUT/"weights.json")["weights"])
    score = z["scores"]
    panel = np.asarray(z["panels"])
    good = (data.read(OUT/"training.json")["effects"][JOINT]["delta"] > 0 and
            score[JOINT] >= score[BASE]+.01-1e-12 and score[JOINT] > max(score[CHOOSER], score[INDEPENDENT])+1e-12
            and np.all(panel[:, 3] >= panel[:, 0]-1e-12))
    z["selected"] = JOINT if good else None
    league.write_locked(OUT/"selection.json", z)


def version(a, seed):
    dst = OUT/"versions"/f"{a}-{seed}.json"
    league.write_locked(dst, study.h.j.manifest([OUT/(a+".json"), OUT/"games-lock.json", OUT/"selection.json"]))
    return dst


def benchmark(job):
    module = primary.ev.previous.old.previous.onpolicy
    with patch.object(module, "policy", policy):
        module.benchmark(job)


def screen(jobs):
    driver = primary.ev.previous.old.previous
    with patch.object(driver, "OUT", OUT), patch.object(driver, "version", version), patch.object(driver, "benchmark", benchmark):
        driver.screen(jobs)


def report():
    stages = ("lock", "features", "fit", "games", "select", "screen")
    assert all((RUN/(k+".status")).read_text().strip() == "0" for k in stages)
    for manifest in (data.read(OUT/"inputs.json")["hashes"], data.read(OUT/"fit-lock.json"), data.read(OUT/"games-lock.json")):
        assert all(league.v1.filehash(data.ROOT/f) == h for f,h in manifest.items())
    z = data.read(OUT/"selection.json")
    weights = data.read(league.OUT/"weights.json")["weights"]
    for j, a in enumerate(ARMS):
        raw = [data.read(path(r, a)) for r in z["fixtures"]]
        assert all(v["score"] == r["scores"][j] and v["digest"] == r["digests"][j] for v,r in zip(raw, z["fixtures"], strict=True))
        rate = sum(w*np.mean([v["score"] for v in raw if v["op"] == op]) for op,w in weights.items())
        np.testing.assert_allclose(rate, z["scores"][a], rtol=0, atol=1e-12)
    official = primary.ev.official(sys.modules[__name__], z["selected"], weights)
    league.write_locked(OUT/"recount.json", dict(scores=z["scores"], official=official, status={k: 0 for k in stages}))
    tr = data.read(OUT/"training.json")
    display = primary.ev.display
    md = ["# Can both heads learn from every physical order in the search menu?", "",
          f"Each variant trained on the same {tr['boards']} first disagreements and three native outcomes per distinct move. The chooser received labels on {tr['chooser_boards']} boards. The proposer received labels on {tr['proposer_boards']}. Training it on the cross-fitted chooser's move changed {tr['changed_targets']} terminal targets. Every deployed decision uses at most one eight-order search.", "",
          "| Policy | Roster-excluded single-turn gain, points [95%] | First 128 | Second 128 | Full-game score | Change vs ordinary search, points [95%] | Changed searched moves / eligible turns |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for j, (a, title) in enumerate(zip(ARMS, TITLES, strict=True)):
        n = lambda k: sum(r["audits"][j].get(k,0) for r in z["fixtures"])
        delta = display(z["paired"][a+"/"+BASE]) if j else "Reference"
        md.append(f"| {title} | {display(tr['effects'][a])} | {z['panels'][0][j]:.2%} | {z['panels'][1][j]:.2%} | {z['scores'][a]:.2%} | {delta} | {n('changed_move')} / {n('fitted_chooser')} |")
    md += ["", f"Joint versus independent training changed the full-game score by {display(z['paired'][JOINT+'/'+INDEPENDENT])} percentage points. The registered promotion decision was **{z['selected'] or 'no candidate advanced'}**.", "",
           "[Training protocol](protocol.md) · [Exact training pairings and native fours](inputs.json) · [All evaluation pairings and submitted fours](../"+study.NAME+"/teams.md) · [Matched outcomes](selection.json)"]
    for label, item in official.items():
        md.append(f"The {label} panel scored {item['score']:.2%} in {item['games']:,} games. [Exact fixtures]({label}-team-matrix.md)")
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("lock", "features", "fit", "games", "select", "screen", "report"))
    ap.add_argument("--jobs", type=int, default=30)
    a = ap.parse_args()
    data.init()
    if a.stage == "features":
        todo = [r for r in data.read(OUT/"inputs.json")["training"] if not boardpath(r["index"]).exists()]
        study.s.old.exp.pool(features, todo, a.jobs)
    elif a.stage in ("games", "screen"):
        globals()[a.stage](a.jobs)
    elif a.stage == "fit":
        train()
    else:
        globals()[a.stage]()

