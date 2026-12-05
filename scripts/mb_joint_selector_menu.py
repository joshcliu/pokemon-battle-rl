"""Measure whether a less restricted final selector has usable counterfactual choices."""
import argparse
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_rollout_precision as p
from eval_mb_rollout_precision import display

data, league, s = p.data, p.league, p.s
NAME = "sketch5-mb-selector-menu"
OUT, RUN = data.ROOT/"results"/NAME, data.ROOT/"runs"/NAME
DRAWS = range(48, 54)
POLICIES = ("narrow", "actor", "expanded", "always_actor")


def lock():
    fixtures = data.read(p.previous.OUT/"held-turn-inputs.json")["fixtures"]
    training = data.read(p.broad.OUT/"inputs.json")["training"]
    pairs = lambda rows: {tuple(sorted((r["own"], r["foe"]))) for r in rows}
    assert len(fixtures) == len(pairs(fixtures)) == 80 and pairs(fixtures).isdisjoint(pairs(training))
    files = [OUT/"protocol.md", Path(__file__), p.previous.OUT/"held-turn-inputs.json",
             Path(p.__file__), Path(p.previous.__file__), league.OUT/"weights.json",
             *[p.modelpath(p.DEEP, k) for k in data.SEEDS]]
    league.write_locked(OUT/"inputs.json", dict(fixtures=fixtures,
        hashes={str(f.relative_to(data.ROOT)): league.v1.filehash(f) for f in files}))


def rootfile(i):
    return RUN/"roots"/f"{i}.json"


def drawpath(i, draw):
    return RUN/"draws"/f"{i}-{draw}.json"


def original(i):
    return data.load_gzip(p.pilot.old.episode_path(p.pilot.old.BRANCH, 0, i))["board"]


@torch.no_grad()
def root(row):
    i, k = row["index"], row["seed"]
    board = original(i)
    menu = data.load_gzip(p.previous.board_path(i))
    assert menu["digest"] == board["digest"] == row["board"]["digest"]
    model = data.read(p.modelpath(p.DEEP, k))
    j = int((p.pilot.old.LOG_PRIOR + menu["p"] @ np.array(model["proposal"], np.float32)).argmax())
    captured = {}
    native = p.previous.native
    plan = native.NATIVE_PLAN

    def capture(*args):
        result = plan(*args)
        if result["ids"] is not None:
            captured.update(actions=[result["pairs"][idx].tolist() for idx in result["ids"]],
                            values=list(map(float, result["values"])))
        return result

    m = data.Match(independent=True)
    try:
        league.league_opponent(m, row["op"], row["own"], row["foe"])
        m.reset(row["own"], row["foe"], row["sim"], row["seat"], preview="native")
        assert (m.lineup, m.opponent.lineup) == (row["lineup"], row["opp_lineup"])
        for step in board["prefix"]:
            m.battle.step(step["choices"])
        assert data.old.digest(m.obs()) == menu["digest"] and m.battle.turn == board["turn"]
        player = p.previous.Player(k, row["own"], row["foe"], p.BASE, {})
        with patch.object(native, "NATIVE_PLAN", capture):
            fallback, packet = player.play(m, m.view, data.batch_obs(m.obs()), force=j)
        assert packet["actions"] == menu["actions"][j] and fallback == packet["actions"][0]
        choices = captured["actions"]
        assert len(choices) == 8 and len(set(map(tuple, choices))) == 8
        frame = s.actor.frame(k, m.obs(), m.view, only=choices)
        assert frame["pairs"].tolist() == choices
        logits = s.actor.frozen(k, s.original.fit.TARGET, s.actor.UPDATES)([frame])[0][0].numpy()
        actor = choices[int(np.argmax(logits))]
        other = [idx for idx, a in enumerate(choices) if a != fallback]
        runner = choices[max(other, key=captured["values"].__getitem__)] if other else fallback
        league.write_locked(rootfile(i), dict(index=i, digest=menu["digest"], shortlist=j, turn=board["turn"],
            actions=[packet["actions"], [fallback, actor], [fallback, runner]], searched=choices,
            actor_logits=logits.tolist(), forecast=captured["values"]))
    finally:
        m.battle.close()


def board_for_draw(i):
    rootinfo = data.read(rootfile(i))
    return dict(original(i), actions=rootinfo["actions"])


def harvest(job):
    with patch.object(p, "source_board", board_for_draw), patch.object(p, "drawpath", drawpath):
        p.run_draw(job)


def stage(key, jobs):
    rows = data.read(OUT/"inputs.json")["fixtures"]
    if key == "roots":
        s.old.exp.pool(root, [r for r in rows if not rootfile(r["index"]).exists()], jobs)
        assert all(rootfile(r["index"]).exists() for r in rows)
        return
    chosen = rows if key == "draws" else [next(r for r in rows if r["seed"] == k and r["op"] == op)
                                            for k in data.SEEDS for op in league.OPPONENTS]
    keys = DRAWS if key == "draws" else (1,)
    tasks = [(r, d) for r in chosen for d in keys]
    rng = np.random.default_rng(731454)
    s.old.exp.pool(harvest, [tasks[ix] for ix in rng.permutation(len(tasks))
                             if not drawpath(tasks[ix][0]["index"], tasks[ix][1]).exists()], jobs)
    physical = verified = 0
    for r, d in tasks:
        i = r["index"]
        rootinfo = data.read(rootfile(i))
        t = data.read(drawpath(i, d))
        assert t["digest"] == rootinfo["digest"] and t["draw"] == d
        physical += t["games"]
        if key == "parity":
            archive = data.load_gzip(p.previous.board_path(i))
            scores = data.read(p.previous.target_path(i))["draws"][d]
            mapped = {tuple(action): reward for pair, scored in zip(archive["actions"], scores, strict=True)
                      for action, reward in zip(pair, scored, strict=True)}
            actual = {tuple(action): reward for pair, scored in zip(rootinfo["actions"], t["scores"], strict=True)
                      for action, reward in zip(pair, scored, strict=True)}
            common = set(mapped) & set(actual)
            assert common and all(actual[a] == mapped[a] for a in common)
            verified += len(common)
    league.write_locked(OUT/(key+".json"), dict(boards=len(chosen), draws=len(tasks),
                                               native_endings=physical, matched_archived_endings=verified))


def report():
    for k in ("lock", "roots", "parity", "draws"):
        assert (RUN/(k+".status")).read_text().strip() == "0"
    spec = data.read(OUT/"inputs.json")
    assert all(league.v1.filehash(data.ROOT/k) == h for k, h in spec["hashes"].items())
    rows = []
    for r in spec["fixtures"]:
        i = r["index"]
        rootinfo = data.read(rootfile(i))
        actions = rootinfo["actions"]
        physical = [actions[0][0], actions[0][1], actions[1][1], actions[2][1]]
        draws = np.array([data.read(drawpath(i, d))["scores"] for d in DRAWS])
        q = np.stack((draws[:, 0, 0], draws[:, 0, 1], draws[:, 1, 1], draws[:, 2, 1]), axis=1)
        values = []
        for train in combinations(range(6), 3):
            test = sorted(set(range(6))-set(train))
            learn, held = q[list(train)].mean(0), q[test].mean(0)
            selected = [menu[int(learn[menu].argmax())] for menu in ([0, 1], [0, 2], [0, 1, 2, 3])]
            values.append((held[[*selected, 2]]-held[0]).tolist())
        rows.append(dict(index=i, seed=r["seed"], op=r["op"], own=r["own"], foe=r["foe"],
                         lineup=r["lineup"], opp_lineup=r["opp_lineup"], seat=r["seat"], sim=r["sim"],
                         turn=rootinfo["turn"], actions=physical, additional=len(set(map(tuple, physical)))-
                         len(set(map(tuple, physical[:2]))), gain=np.mean(values, axis=0).tolist()))
    rng = np.random.default_rng(6234002)
    point = np.zeros(4)
    bs = np.zeros((16000, 4))
    by = {}
    for op, w in data.read(league.OUT/"weights.json")["weights"].items():
        x = np.array([r["gain"] for r in rows if r["op"] == op])
        by[op] = x.mean(0).tolist()
        point += w*x.mean(0)
        bs += w*x[rng.integers(len(x), size=(len(bs), len(x)))].mean(axis=1)

    def effect(center, samples):
        return dict(delta=center, interval=np.quantile(samples, [.025, .975]).tolist())

    changes = {key: effect(point[j], bs[:, j]) for j, key in enumerate(POLICIES)}
    primary = effect(point[2]-point[0], bs[:, 2]-bs[:, 0])
    actor = effect(point[1]-point[0], bs[:, 1]-bs[:, 0])
    proceed = bool(primary["delta"] >= .01 and all(by[op][2] > by[op][0] for op in league.OLD))
    league.write_locked(OUT/"decision.json", dict(rows=rows, by_opponent=by, gains=changes,
        expanded_vs_narrow=primary, actor_vs_narrow=actor, proceed=proceed))
    total = data.read(OUT/"draws.json")["native_endings"]
    md = ["# Which candidate moves give a joint selector useful choices?", "",
          f"We restored 80 held training-roster positions. All four incumbent seeds used their fitted proposer and eight searched legal move pairs. Six new matched continuations per distinct move cost {total:,} native game endings. Expanding the selector menu added a distinct move on {sum(r['additional'] > 0 for r in rows)} boards.", "",
          "| Choice using three endings | Gain over keeping search on three independent endings, points [95%] |",
          "|---|---:|"]
    for key, label in zip(POLICIES, ("Original alternative", "PPO actor’s favorite",
            "Original alternative, actor favorite and forecast runner-up", "Always take the PPO favorite"), strict=True):
        md.append(f"| {label} | {display(changes[key])} |")
    md += ["", f"The actor-only menu changed estimated opportunity by {display(actor)} points relative to the original. The expanded menu changed it by **{display(primary)}**. A chooser conditioned on future endings is a diagnostic for repeatable differences between moves. A playable chooser has to infer those differences from the public board.", "",
           "| Opponent | Expanded minus original, points |", "|---|---:|"]
    md.extend(f"| {op} | {100*(v[2]-v[0]):+.2f} |" for op, v in by.items())
    md += ["", f"The predeclared criterion for collecting new training targets was **{'met' if proceed else 'not met'}**.",
           "", "[Locked protocol](protocol.md) · [All 80 team pairings, native fours, commands and paired outcomes](decision.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("lock", "roots", "parity", "draws", "report"))
    parser.add_argument("--jobs", type=int, default=24)
    args = parser.parse_args()
    data.init()
    if args.stage == "lock":
        lock()
    elif args.stage == "report":
        report()
    else:
        stage(args.stage, args.jobs)

