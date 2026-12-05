"""Decompose the two first-disagreement heads on matched full games and held interventions."""
import argparse
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np

import eval_mb_first_disagreement as primary

fit, study, data, league = primary.fit, primary.study, primary.data, primary.league
OUT, RUN = study.OUT, study.RUN
PROPOSER, CHOOSER = "firstproposeronly", "firstchooseronly"
ARMS = (study.BASE, PROPOSER, CHOOSER, fit.FIRST)
LABELS = ("Incumbent search", "Proposer alone", "Chooser alone", "Both heads")


def lock():
    paths = [Path(__file__), OUT / "components-protocol.md", OUT / "inputs.json",
             Path(primary.__file__), Path(fit.__file__), Path(study.__file__)]
    league.write_locked(OUT / "components-lock.json", study.h.j.manifest(paths))


def policy(seed, arm, own, foe, audit):
    assert arm in (PROPOSER, CHOOSER)
    player = study.Player(seed, own, foe, audit)
    proposer, chooser = fit.heads(fit.FIRST)

    def act(match, view, raw):
        rec = player.menu(match, view, raw, lambda x: arm == PROPOSER and fit.accepts(x, proposer))
        override = (arm == CHOOSER and rec["actions"][0] != rec["actions"][1]
                    and fit.accepts(rec["x"], chooser))
        return rec["actions"][int(override)]
    return act


def game(job):
    runner = study.s.old.exp.games
    with patch.object(runner, "RUN", RUN), patch.object(runner, "policy", policy):
        runner.game(job)


def games(jobs):
    rows = data.read(OUT / "inputs.json")["matrix"]
    league.write_locked(OUT / "components-game-lock.json", study.h.j.manifest(
        [OUT / "components-lock.json", OUT / (fit.FIRST + ".json")]))
    tasks = [(r, a) for r in rows for a in ARMS[1:3] if not primary.path(r, a).exists()]
    rng = np.random.default_rng(32972512)
    study.s.old.exp.pool(game, [tasks[i] for i in rng.permutation(len(tasks))], jobs)


def held_gain(row, params):
    if not row["disagreements"]:
        return np.zeros(7)
    i = row["index"]
    b = study.rollout(i)["first"]
    endings = [data.read(study.endpoint(i, b["frame"], d)) for d in range(140, 140 + study.drawcount(b))]
    assert all(e["digest"] == b["digest"] for e in endings)
    scores = np.asarray([e["scores"] for e in endings]).reshape(len(endings), 4)
    j, k = fit.route(b, params)
    alt = int(b["actions"][0][0] != b["actions"][0][1] and fit.accepts(b["chooser"][0], params[1]))
    routed = [0, 2*j, alt, 2*j+k]
    values = list((scores[:, routed] - scores[:, [0]]).mean(axis=0))
    orders = [tuple(a) for menu in b["actions"] for a in menu]
    for subset in ((0, 2), (0, 1), (0, 1, 2, 3)):
        unique = list(dict.fromkeys(orders[t] for t in subset))
        ids = [orders.index(order) for order in unique]
        tests = []
        for pair in combinations(range(len(scores)), 2):
            pick = ids[scores[list(pair)][:, ids].mean(axis=0).argmax()]
            tests.extend(scores[t, pick] - scores[t, 0] for t in range(len(scores)) if t not in pair)
        values.append(np.mean(tests))
    return np.array(values)


def intervals(x, boots):
    return [{"delta": float(v), "interval": np.quantile(boots[:, j], [.025, .975]).tolist()}
            for j, v in enumerate(x)]


def report():
    for stage in ("report", "component-games"):
        assert (RUN / (stage + ".status")).read_text().strip() == "0"
    for receipt in ("components-lock.json", "components-game-lock.json"):
        assert all(league.v1.filehash(data.ROOT / f) == v for f, v in data.read(OUT / receipt).items())
    weights = data.read(league.OUT / "weights.json")["weights"]
    rows = []
    for r in data.read(OUT / "inputs.json")["matrix"]:
        games = [data.read(primary.path(r, a)) for a in ARMS]
        assert all(all(g[k] == v for k, v in r.items()) and g["lineup"] == games[0]["lineup"]
                   and g["opp_lineup"] == games[0]["opp_lineup"] for g in games)
        values = [g["score"] for g in games]
        interaction = values[3] - values[1] - values[2] + values[0]
        rows.append(dict(**r, scores=values + [interaction, 0.], digests=[v["digest"] for v in games]))
    stats = primary.ev.statistics(rows, (*ARMS, "interaction", "zero"), weights)
    negative = stats["paired"].pop("zero/interaction")
    synergy = {"delta": -negative["delta"], "interval": [-v for v in negative["interval"][::-1]]}
    rec = data.read(OUT / "recount.json")
    for a in (ARMS[0], ARMS[3]):
        np.testing.assert_allclose(stats["scores"][a], rec["scores"][a], rtol=0, atol=1e-12)
    params = fit.heads(fit.FIRST)
    blind = data.read(OUT / "held-rollins.json")
    outcomes = np.stack([held_gain(r, params) for r in blind])
    boot = np.zeros((16000, 7))
    point = np.zeros(7)
    rng = np.random.default_rng(31078661)
    for op, w in weights.items():
        x = outcomes[[i for i, r in enumerate(blind) if r["op"] == op]]
        point += w*x.mean(0)
        boot += w*x[rng.integers(len(x), size=(len(boot), len(x)))].mean(1)
    held = intervals(point, boot)
    oracle = intervals(np.array([point[6]-point[5]]), (boot[:, 6]-boot[:, 5])[:, None])[0]
    np.testing.assert_allclose(point[3], data.read(OUT / "held.json")["effects"]["first"][fit.FIRST]["delta"], atol=1e-12)
    paired = {a+"/"+b: stats["paired"][a+"/"+b] for i, a in enumerate(ARMS) for b in ARMS[:i]}
    rates = {a: stats["scores"][a] for a in ARMS}
    league.write_locked(OUT / "components.json", dict(rates=rates, paired=paired, interaction=synergy,
                        held=held, oracle_increment=oracle, fixtures=rows))
    display = primary.ev.display
    md = ["# Which head earned the return?", "",
          "| Fixed first-trained heads | Held first decision, Δ points [95%] | Full-game score | Full-game Δ vs incumbent, points [95%] | Changed transcripts / 256 |",
          "|---|---:|---:|---:|---:|"]
    for j, (arm, title) in enumerate(zip(ARMS, LABELS, strict=True)):
        effect = display(paired[arm+"/"+ARMS[0]]) if j else "Reference"
        changed = sum(r["digests"][0] != r["digests"][j] for r in rows)
        md.append(f"| {title} | {display(held[j])} | {rates[arm]:.2%} | {effect} | {changed} |")
    md += ["", f"Across 256 complete games per cell, the shortlist-by-chooser interaction was {display(synergy)} percentage points. Enabling both compared with the proposer alone changed the score by {display(paired[fit.FIRST+'/'+PROPOSER])} points. Compared with the chooser alone the change was {display(paired[fit.FIRST+'/'+CHOOSER])} points.", "",
           f"Across all {len(blind)} held games, choosing between the two fallback orders with two rollout seeds per candidate and scoring on a separate seed gained {display(held[4])} points. Switching between the incumbent menu's two final orders gained {display(held[5])} points. Considering all distinct orders in the four routes gained {display(held[6])} points. The incremental gain from opening the second menu over using only the incumbent menu was {display(oracle)} points.", "",
           "These branch comparisons change one decision and then return play to the incumbent. Selection from rollout outcomes is an information diagnostic. The four complete-game cells use only public battle inputs, fixed learned heads and one search per turn.", "",
           "[Sampling protocol](components-protocol.md) · [Exact team matrix and submitted fours](teams.md) · [Paired outcomes](components.json)"]
    (OUT / "components.md").write_text("\n".join(md)+"\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("lock", "games", "report"))
    ap.add_argument("--jobs", type=int, default=32)
    args = ap.parse_args()
    data.init()
    if args.stage == "games":
        games(args.jobs)
    elif args.stage == "lock":
        lock()
    else:
        report()

