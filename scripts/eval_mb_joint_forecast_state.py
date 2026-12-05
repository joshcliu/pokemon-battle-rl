"""Measure two visible board reconstruction fixes in otherwise identical joint planners."""
import argparse
import functools
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import eval_mb_natural_actor_ppo as actor_eval
import mb_partner_proposals as gate
import resume_mb_actor_targets as recovery


study, data, league, inc = actor_eval.study, actor_eval.data, actor_eval.league, actor_eval.inc
NAME = "sketch5-mb-joint-forecast-state"
RUN, OUT = data.ROOT / "runs" / NAME, data.ROOT / "results" / NAME
ARMS = ("original", "streak", "hazards", "both")
LABEL = dict(streak="publicprotectstreak", hazards="publicswitchhazards", both="publicstreakandhazards")


def helper(arm):
    return inc.helper("modalreply") if arm == "original" else RUN / "helpers" / f"{arm}.cjs"


def lock():
    assert int((RUN / "reference_probe.status").read_text()) == 0
    matrix = []
    for fixture in actor_eval.matches():
        for rep in (0, 1):
            ref = data.read(inc.trial_path("modalreply", fixture, rep))
            matrix.append(dict(**fixture, rep=rep, sim=ref["sim"], lineup=ref["lineup"], opp_lineup=ref["opp_lineup"], original=ref["reward"]))
    assert len(matrix) == 128
    paths = [Path(__file__), OUT / "protocol.md", OUT / "native-probe.json", data.ROOT / "simulator/check_mb_joint_plan_state.cjs",
             *[helper(arm) for arm in ARMS], *[inc.OUT / "versions" / f"modalreply-{s}.json" for s in data.SEEDS]]
    league.write_locked(OUT / "inputs.json", dict(matrix=matrix, files={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in paths}))


@functools.lru_cache(maxsize=4)
def service(arm):
    with patch.object(data, "helper", lambda: helper(arm)):
        return data.Service()


def actor(s, own, foe, arm, counts):
    backend = service(arm)
    with patch.object(data, "service", lambda: backend):
        ordinary = data.policy(s, own, foe, inc.ev.gate.fitted(s))
    forecast = backend.forecast

    def audited(position, orders, beliefs, depth):
        streak = any(m and m["protect"] > 0 for m in position["own"] + position["foe"])
        hazards = any(name.replace("_", "").lower() in {"spikes", "stealthrock"} for side in position["sides"] for name in side)
        counts["calls"] += 1
        counts["streak"] += int(streak)
        counts["hazards"] += int(hazards)
        return forecast(position, orders, beliefs, depth)

    def play(m, view, raw):
        with patch.object(backend, "forecast", audited):
            return ordinary(m, view, raw)
    return play


def destination(r, arm):
    return RUN / "games" / arm / f"{r['index']}-{r['rep']}.json"


@torch.no_grad()
def game(task):
    r, arm = task
    path = destination(r, arm)
    if path.exists():
        return
    counts = dict(calls=0, streak=0, hazards=0)
    choose = actor(r["seed"], r["own"], r["foe"], arm, counts)
    match = data.Match()
    league.league_opponent(match, r["op"], r["own"], r["foe"])
    match.reset(r["own"], r["foe"], r["sim"], r["seat"], preview="native")
    assert (match.lineup, match.opponent.lineup) == (r["lineup"], r["opp_lineup"])
    torch.manual_seed(r["sim"] + 700000000)
    while True:
        finished, reward = match.step(choose(match, match.view, data.batch_obs(match.obs())))
        if finished:
            break
    if arm == "original":
        assert reward == r["original"]
    league.write_locked(path, dict(**r, arm=arm, reward=reward, counts=counts))


def select(jobs):
    matrix = data.read(OUT / "inputs.json")["matrix"]
    tasks = [(r, a) for r in matrix for a in ARMS if not destination(r, a).exists()]
    rng = np.random.default_rng(79209314)
    with patch.object(study, "init", recovery.init):
        study.pool(game, [tasks[k] for k in rng.permutation(len(tasks))], jobs)
    rows = []
    for r in matrix:
        games = [data.read(destination(r, a)) for a in ARMS]
        assert all(all(g[k] == v for k, v in r.items()) for g in games)
        rows.append(dict(**r, scores=[(1 + g["reward"]) / 2 for g in games], counts=[g["counts"] for g in games]))
    weights = data.read(league.OUT / "weights.json")["weights"]
    avg = np.zeros(4)
    boot = np.zeros((20000, 4))
    by_op = {}
    for op, w in weights.items():
        groups = {}
        for r in rows:
            if r["op"] == op:
                groups.setdefault(r["index"], []).append(r["scores"])
        x = np.stack([np.mean(v, axis=0) for v in groups.values()])
        by_op[op] = dict(zip(ARMS, x.mean(axis=0).tolist(), strict=True))
        avg += w * x.mean(axis=0)
        boot += w * x[rng.integers(len(x), size=(len(boot), len(x)))].mean(axis=1)
    assert np.isclose(avg[0], data.read(inc.OUT / "selection.json")["scores"]["modalreply"])
    order = [3, 1, 2]
    best = max(order, key=lambda k: avg[k])
    selected = ARMS[best] if avg[best] - avg[0] >= .01 else None
    effects = {}
    for key, coeff in (("streak", [-1,1,0,0]), ("hazards", [-1,0,1,0]), ("both", [-1,0,0,1]), ("interaction", [1,-1,-1,1])):
        effects[key] = dict(delta=avg @ coeff, interval=np.quantile(boot @ coeff, [.025,.975]).tolist())
    exposure = {k:sum(r["counts"][0][k] for r in rows) for k in ("calls","streak","hazards")}
    league.write_locked(OUT / "selection.json", dict(scores=dict(zip(ARMS, avg.tolist(), strict=True)),
            effects=effects, exposure=exposure, selected=selected, by_opponent=by_op, fixtures=rows))
    print(avg, exposure, selected, flush=True)


def version(label, seed):
    paths = [OUT / "inputs.json", OUT / "selection.json", inc.OUT / "versions" / f"modalreply-{seed}.json"]
    dest = OUT / "versions" / f"{label}-{seed}.json"
    league.write_locked(dest, {str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in paths})
    return dest


def play_league(job):
    name, task = job
    if name == "parent":
        return inc.ev.play(job)
    arm = next(k for k, v in LABEL.items() if name == v)
    def factory(mode, seed, own, foe, role, checkpoint=None):
        if role != "candidate":
            return data.context.ORIGINAL(mode, seed, own, foe, role, checkpoint)
        return actor(seed, own, foe, arm, dict(calls=0, streak=0, hazards=0))
    with patch.object(league, "battle_policy", factory):
        league.play(task)


def report():
    assert all(int((RUN / f"{k}.status").read_text()) == 0 for k in ("reference_probe","lock","select","screen"))
    summary = data.read(OUT / "selection.json")
    verified = data.read(OUT / "verified.json")
    exp = summary["exposure"]
    md = ["# Correcting visible Protect streaks and switch hazards in joint planning", "",
          f"The original candidate made {exp['calls']} search calls in the 128 validation games. A visible Protect streak occurred on {exp['streak']} calls and Spikes or Stealth Rock on {exp['hazards']}. The native probe checked the estimated board against two real Showdown move requests and the HP lost on switching.", "",
          "| Public board used for search | Weighted full-game score | Change from original, points [paired 95%] |",
          "|---|---:|---:|"]
    for a, title in zip(ARMS, ("Original","Protect corrected","Spikes and Stealth Rock restored","Both changes"), strict=True):
        d = summary["effects"].get(a)
        effect = "Reference" if d is None else f"{100*d['delta']:+.2f} [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}]"
        md.append(f"| {title} | {summary['scores'][a]:.2%} | {effect} |")
    md += [""]
    if verified["screen"]:
        md.append(f"The selected forecaster scored {verified['screen']['weighted_score']:.2%} on the 640-game league.")
    else:
        md.append("All revised forecasters fell short of the one-point promotion threshold.")
    if verified["confirmation"]:
        md.append(f"The independent 1,280-game confirmation scored {verified['confirmation']['weighted_score']:.2%}.")
    md += ["", "[Protocol](protocol.md) · [Native simulator checks](native-probe.json) · [Exact team pairs, fours, opponents and seeds](inputs.json) · [Matched scores and exposure per fixture](selection.json) · [League verification](verified.json)"]
    (OUT / "README.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("lock","select","screen","report"))
    p.add_argument("--jobs", type=int, default=20)
    args = p.parse_args()
    data.init()
    if args.stage == "lock":
        lock()
    elif args.stage == "select":
        select(args.jobs)
    elif args.stage == "screen":
        choice = data.read(OUT / "selection.json")["selected"]
        with patch.object(gate, "OUT", OUT), patch.object(gate, "ARM", LABEL.get(choice)), patch.object(gate, "version", version), patch.object(gate, "play", play_league):
            gate.screen(args.jobs)
    else:
        report()

