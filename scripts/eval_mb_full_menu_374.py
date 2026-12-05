"""Matched full-game validation for the 374-position eight-order training experiment."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import mb_full_menu_374 as training
import mb_first_joint_credit as narrow
import mb_search_guided_heads as old_search
import mb_spread_factorial as spread

full, study, data, league = training.full, training.study, training.data, training.league
OUT, RUN = training.OUT, training.RUN
BASE, IND, JOINT = full.BASE, full.INDEPENDENT, full.JOINT
BEFORE, REPLY = old_search.BASE, spread.REPLY
PRIMARY = (BASE, IND, JOINT)
ARMS = (BASE, BEFORE, REPLY, IND, JOINT)
OLD_JOINT, NARROW, OLD_IND = "joint64", "narrow374", "independent64"
ALL = (BASE, BEFORE, REPLY, OLD_IND, OLD_JOINT, NARROW, IND, JOINT)
TITLES = {BASE: "Ordinary search", BEFORE: "Search before learned shortlist correction",
          REPLY: "Search with learned opponent stat profiles", IND: "Independent eight-move heads, 374 boards",
          JOINT: "Joint eight-move heads, 374 boards", OLD_IND: "Independent eight-move heads, 64 boards",
          OLD_JOINT: "Joint eight-move heads, 64 boards", NARROW: "Narrow chooser with downstream credit, 374 boards"}


def lock():
    a = data.read(OUT/"inputs.json")["matrix"]
    assert a == data.read(full.OUT/"inputs.json")["matrix"] == data.read(narrow.OUT/"inputs.json")["matrix"]
    assert len(a) == 256 and len({(r["index"], r["direction"]) for r in a}) == 256
    files = [Path(__file__), OUT/"inputs.json", OUT/"search-controls.md", Path(old_search.__file__),
             Path(spread.__file__), spread.parent.OUT/"fitted.json", full.OUT/"selection.json",
             narrow.OUT/"selection.json", study.OUT/"selection.json", league.OUT/"weights.json"]
    league.write_locked(OUT/"evaluation-lock.json", study.h.j.manifest(files))


def path(r, arm):
    if arm == BASE:
        return full.primary.path(r, BASE)
    if arm in (OLD_IND, OLD_JOINT):
        return full.path(r, IND if arm == OLD_IND else JOINT)
    if arm == NARROW:
        return narrow.path(r, narrow.DOWN)
    return RUN/"games"/arm/f"{r['index']}-{r['direction']}.json"


def policy(seed, arm, own, foe, audit):
    if arm == BEFORE:
        return old_search.policy(seed, BEFORE, own, foe, audit)
    if arm in (REPLY, spread.PARITY_BASE):
        return spread.policy(seed, arm, own, foe, audit)
    assert arm in (IND, JOINT)
    with training.locations():
        return full.policy(seed, arm, own, foe, audit)


def game(job):
    runner = study.s.old.exp.games
    with patch.object(runner, "RUN", RUN), patch.object(runner, "policy", policy):
        runner.game(job)


def controls(jobs):
    rows = data.read(OUT/"inputs.json")["matrix"]
    sample = [next(r for r in rows if r["seed"] == k and r["op"] == op) for k in data.SEEDS for op in league.OPPONENTS]
    def run(tasks):
        study.s.old.exp.pool(game, [job for job in tasks if not path(*job).exists()], jobs)
    run([(r, spread.PARITY_BASE) for r in sample])
    for r in sample:
        a = data.read(path(r, BASE))
        b = data.read(path(r, spread.PARITY_BASE))
        assert all(a[k] == b[k] for k in (*r, "digest", "score", "lineup", "opp_lineup"))
    league.write_locked(OUT/"search-parity.json", [dict(index=r["index"], direction=r["direction"],
                        seed=r["seed"], op=r["op"], digest=data.read(path(r, BASE))["digest"]) for r in sample])
    tasks = [(r, a) for r in rows for a in (BEFORE, REPLY)]
    rng = np.random.default_rng(638174)
    run([tasks[i] for i in rng.permutation(len(tasks))])


def games(jobs):
    files = [OUT/"evaluation-lock.json", OUT/"fit-lock.json", OUT/"training.json", OUT/(IND+".json"), OUT/(JOINT+".json")]
    league.write_locked(OUT/"games-lock.json", study.h.j.manifest(files))
    independent, joint = [data.read(OUT/(a+".json")) for a in (IND, JOINT)]
    assert independent["chooser"] == joint["chooser"]
    rows = data.read(OUT/"inputs.json")["matrix"]
    tasks = [(r, a) for r in rows for a in (IND, JOINT) if not path(r, a).exists()]
    order = np.random.default_rng(7160359).permutation(len(tasks))
    study.s.old.exp.pool(game, [tasks[i] for i in order], jobs)


def report():
    stages = ("lock", "boards", "draws", "verify", "fit", "eval-lock", "controls", "games")
    assert all((RUN/(k+".status")).read_text().strip() == "0" for k in stages)
    cfg = data.read(OUT/"inputs.json")
    for receipt in (cfg["hashes"], *[data.read(OUT/name) for name in ("evaluation-lock.json","games-lock.json","fit-lock.json")]):
        assert all(league.v1.filehash(data.ROOT/f) == h for f,h in receipt.items())
    weights = data.read(league.OUT/"weights.json")["weights"]
    rows = []
    for r in cfg["matrix"]:
        g = [data.read(path(r, a)) for a in ALL]
        assert all(all(x[k] == v for k,v in r.items()) and x["lineup"] == g[0]["lineup"]
                   and x["opp_lineup"] == g[0]["opp_lineup"] for x in g)
        rows.append(dict(**r, lineup=g[0]["lineup"], opp_lineup=g[0]["opp_lineup"], scores=[x["score"] for x in g],
                         digests=[x["digest"] for x in g], audits=[x["audit"] for x in g]))
    stats = full.primary.ev.statistics(rows, ALL, weights)
    totals = {}
    for j, a in enumerate(ALL):
        results = [data.read(path(r,a)) for r in cfg["matrix"]]
        rate = sum(w*np.mean([r["score"] for r in results if r["op"] == op]) for op,w in weights.items())
        np.testing.assert_allclose(rate, stats["scores"][a], rtol=0, atol=1e-12)
        score = np.asarray([r["score"] for r in results])
        totals[a] = {k:int(sum(score==x)) for k,x in (("wins",1.),("draws",.5),("losses",0.))}
        assert sum(totals[a].values()) == 256
    previous = data.read(full.OUT/"recount.json")["scores"]
    narrow_rates = data.read(narrow.OUT/"recount.json")["scores"]
    for a,v in ((OLD_IND,previous[IND]),(OLD_JOINT,previous[JOINT]),(BASE,previous[BASE]),(NARROW,narrow_rates[narrow.DOWN])):
        np.testing.assert_allclose(stats["scores"][a], v, rtol=0, atol=1e-12)
    league.write_locked(OUT/"selection.json", stats)
    league.write_locked(OUT/"recount.json", dict(scores=stats["scores"], totals=totals, stages={k:0 for k in stages},
                        roster_pairs=len({tuple(sorted((r["own"],r["foe"]))) for r in rows}),
                        weights=weights, seeds=list(data.SEEDS)))
    tr = data.read(OUT/"training.json")
    costs = data.read(training.LABELS/"verified.json")["counts"]
    display = full.primary.ev.display
    md = ["# Eight-move search with 374 matched training positions", "",
          f"All learned eight-move heads in the primary comparison saw the same {tr['boards']} first disagreements from 1,024 training-roster games. The three paired terminal draws per distinct physical action provided {costs['all_labels']:,} action outcomes. We reused {costs['reused_labels']:,} action outcomes and collected {costs['new_labels']:,} new ones, plus {costs['new_parity_replays']} matching replays. No evaluation roster entered fitting.", "",
          "| Policy | W–D–L | First 128 | Second 128 | Weighted score | Change vs ordinary search, points [95%] |",
          "|---|---:|---:|---:|---:|---:|"]
    for a in PRIMARY:
        j = ALL.index(a); t=totals[a]
        diff = "Reference" if a == BASE else display(stats["paired"][a+"/"+BASE])
        md.append(f"| {TITLES[a]} | {t['wins']}–{t['draws']}–{t['losses']} | {stats['panels'][0][j]:.2%} | {stats['panels'][1][j]:.2%} | {stats['scores'][a]:.2%} | {diff} |")
    md += ["", "| Paired comparison | Weighted difference, points [95%] | Games improved | Games worsened |",
           "|---|---:|---:|---:|"]
    for a,b in ((JOINT,IND),(JOINT,BASE),(IND,BASE),(JOINT,OLD_JOINT),(IND,OLD_IND),(JOINT,NARROW),(JOINT,REPLY)):
        v = stats["paired"][a+"/"+b]
        md.append(f"| {TITLES[a]} vs {TITLES[b]} | {display(v)} | {v['improved']} | {v['worsened']} |")
    md += ["", "## What changed in training and play", "",
           f"The public chooser was numerically identical in the two 374-board policies. It had {tr['chooser_boards']} fitting boards and the proposer had {tr['proposer_boards']}. Using the cross-fitted chooser's selected actions changed {tr['changed_targets']} proposer return targets. On positions evaluated with both rosters excluded from fitting, single-decision gain versus the original move was {display(tr['effects'][IND])} points for independent heads and {display(tr['effects'][JOINT])} for joint training.", "",
           "| Policy | Times alternate menu used | Changed final moves / eligible search decisions |",
           "|---|---:|---:|"]
    for a in (IND,JOINT):
        j=ALL.index(a)
        def count(key):return sum(r["audits"][j].get(key,0) for r in rows)
        md.append(f"| {TITLES[a]} | {count('alternate_menu')} | {count('changed_move')} / {count('fitted_chooser')} |")
    md += ["", "## Previously trained search controls", "",
           "Ordinary search includes the incumbent's trained proposer and leaf evaluation. The earlier planner control removes the learned shortlist correction and retains the shared pretrained components. The second control uses learned tournament stat profiles when forecasting opposing replies. Its baseline mode reproduced every action transcript on 20 fixtures.", "",
           "| Policy | W–D–L | Weighted score | Change vs ordinary search, points [95%] |",
           "|---|---:|---:|---:|"]
    for a in (BEFORE,REPLY,OLD_IND,OLD_JOINT,NARROW):
        t=totals[a];d=display(stats["paired"][a+"/"+BASE])
        md.append(f"| {TITLES[a]} | {t['wins']}–{t['draws']}–{t['losses']} | {stats['scores'][a]:.2%} | {d} |")
    md += ["", "## Performance by opponent", "",
           "| Opponent | Games per policy | Weight | Ordinary | Independent | Joint |",
           "|---|---:|---:|---:|---:|---:|"]
    for op,w in weights.items():
        cell = [r for r in rows if r["op"] == op]
        md.append(f"| {op} | {len(cell)} | {w:.2%} | "+" | ".join(f"{np.mean([r['scores'][ALL.index(a)] for r in cell]):.2%}" for a in PRIMARY)+" |")
    md += ["", "Each of 128 reciprocal team pairs contributed two games from native team preview on checkpoint seeds 2–5. The 95% intervals resample matched reciprocal pairs within opponent and panel. These same development matchups have been examined in previous studies.", "",
           "[Protocol](protocol.md) · [Exact 374 positions, roster pairs and evaluation schedule](inputs.json) · [Submitted fours and six-Pokémon roster names](../"+study.NAME+"/teams.md) · [Every paired outcome](selection.json) · [Independent recount](recount.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("lock","controls","games","report"))
    p.add_argument("--jobs", type=int, default=48)
    a = p.parse_args()
    data.init()
    if a.stage in ("controls","games"):
        globals()[a.stage](a.jobs)
    elif a.stage == "lock":
        lock()
    else:
        report()

