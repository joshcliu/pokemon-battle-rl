"""Cross downstream move credit with out-of-fold proposer reach at the first disagreement."""
import argparse
from functools import lru_cache
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import eval_mb_first_disagreement as primary

fit, study, data, league = primary.fit, primary.study, primary.data, primary.league
NAME = "sketch5-mb-first-joint-credit"
OUT, RUN = data.ROOT/"results"/NAME, data.ROOT/"runs"/NAME
BASE, INDEPENDENT, DOWN, REACH, BOTH = study.BASE, "firstcreditindependent", fit.FIRST, "firstcreditreach", "firstcredittwoway"
ARMS = (BASE, INDEPENDENT, DOWN, REACH, BOTH)
TITLES = ("Ordinary search", "Independent targets", "Downstream credit only", "Reach weighting only", "Credit in both directions")
NEW = (INDEPENDENT, REACH, BOTH)


def lock():
    cfg = data.read(study.OUT/"inputs.json")
    files = [Path(__file__), OUT/"protocol.md", study.OUT/"inputs.json", Path(fit.__file__), Path(primary.__file__)]
    league.write_locked(OUT/"inputs.json", dict(matrix=cfg["matrix"], hashes=study.h.j.manifest(files)))


def proposer_row(row, board, q, chooser=None):
    if not board["offer_changed"]:
        return None
    def final(j):
        return int(chooser is not None and board["actions"][j][0] != board["actions"][j][1]
                   and fit.accepts(board["chooser"][j], chooser))
    return dict(index=row["index"], op=row["op"], seed=row["seed"], x=[board["proposer"]],
                y=[q[1, final(1)] - q[0, final(0)]])


def learn(rows, width):
    return fit.regression([r for r in rows if r is not None], width)


def train():
    parent = data.read(study.OUT/(DOWN+".json"))
    league.write_locked(OUT/"fit-lock.json", study.h.j.manifest(
        [OUT/"inputs.json", study.OUT/"fit-lock.json", study.OUT/(DOWN+".json")]))
    folds = {int(i): f for i, f in parent["folds"].items()}
    boards = {}
    for r in data.read(study.OUT/"training-rollins.json"):
        if r["disagreements"]:
            b = study.rollout(r["index"])["first"]
            boards[r["index"]] = (r, b, fit.targets(r["index"], b))
    assert set(boards) == set(folds)
    independent = {i: proposer_row(*entry) for i, entry in boards.items()}
    width = len(next(iter(boards.values()))[1]["proposer"])
    indices = tuple(boards)
    all_folds = tuple(range(4))

    @lru_cache(None)
    def first_proposer(excluded):
        return learn([independent[i] for i in indices if folds[i] not in excluded], width)

    def reach_chooser(outer=None):
        rows = []
        counts = [0, 0, 0]
        for i, (r, b, q) in boards.items():
            if folds[i] == outer:
                continue
            excluded = tuple(sorted({folds[i]} | ({outer} if outer is not None else set())))
            chosen = int(b["offer_changed"] and fit.accepts(b["proposer"], first_proposer(excluded)))
            js = [j for j in (0, 1) if b["actions"][j][0] != b["actions"][j][1]]
            if not js:
                continue
            scales = np.sqrt([1.6 if j == chosen else .4 for j in js])
            rows.append(dict(index=i, op=r["op"], seed=r["seed"], x=b["chooser"][js]*scales[:, None],
                             y=(q[js, 1]-q[js, 0])*scales))
            counts[chosen] += 1
            counts[2] += len(js)
        return learn(rows, 233), counts

    equal_chooser = np.asarray(parent["chooser"])
    weighted_chooser, counts = reach_chooser()
    staged_rows, different = [], 0
    for f in all_folds:
        chooser, _ = reach_chooser(f)
        for i in indices:
            if folds[i] != f:
                continue
            entry = proposer_row(*boards[i], chooser=chooser)
            if entry is not None:
                staged_rows.append(entry)
                different += int(entry["y"][0] != independent[i]["y"][0])
    indep_proposer = first_proposer(())
    coupled = learn(staged_rows, width)
    for arm, (p, c) in zip(NEW, ((indep_proposer, equal_chooser), (indep_proposer, weighted_chooser),
                                 (coupled, weighted_chooser)), strict=True):
        league.write_locked(OUT/(arm+".json"), dict(proposer=p.tolist(), chooser=c.tolist()))
    assert np.array_equal(heads(DOWN)[1], heads(INDEPENDENT)[1])
    assert np.array_equal(heads(REACH)[0], heads(INDEPENDENT)[0])
    assert np.array_equal(heads(REACH)[1], heads(BOTH)[1])
    league.write_locked(OUT/"training.json", dict(eligible=len(boards), proposer_boards=len(staged_rows),
                        chooser_baseline_reach=counts[0], chooser_alternate_reach=counts[1], chooser_terms=counts[2],
                        changed_downstream=parent["changed_proposer_targets"], changed_two_way=different))


@lru_cache(maxsize=4)
def heads(arm):
    if arm == DOWN:
        return fit.heads(DOWN)
    d = data.read(OUT/(arm+".json"))
    return np.array(d["proposer"]), np.array(d["chooser"])


def policy(seed, arm, own, foe, audit):
    if arm in (BASE, DOWN):
        return fit.policy(seed, arm, own, foe, audit)
    params = heads(arm)
    with patch.object(fit, "heads", lambda _: params):
        return fit.policy(seed, arm, own, foe, audit)


def path(r, arm):
    if arm in (BASE, DOWN):
        return primary.path(r, arm)
    return RUN/"games"/arm/f"{r['index']}-{r['direction']}.json"


def game(job):
    runner = study.s.old.exp.games
    with patch.object(runner, "RUN", RUN), patch.object(runner, "policy", policy):
        runner.game(job)


def games(jobs):
    league.write_locked(OUT/"games-lock.json", study.h.j.manifest(
        [OUT/"fit-lock.json", OUT/"training.json", *[OUT/(a+".json") for a in NEW]]))
    tasks = [(r, a) for r in data.read(OUT/"inputs.json")["matrix"] for a in NEW if not path(r, a).exists()]
    rng = np.random.default_rng(1685042)
    study.s.old.exp.pool(game, [tasks[i] for i in rng.permutation(len(tasks))], jobs)


def held():
    rows = []
    weights = data.read(league.OUT/"weights.json")["weights"]
    for r in data.read(study.OUT/"held-rollins.json"):
        gains = [0.]*len(ARMS)
        if r["disagreements"]:
            b = study.rollout(r["index"])["first"]
            q = fit.targets(r["index"], b)
            for j, a in enumerate(ARMS[1:], 1):
                gains[j] = q[fit.route(b, heads(a))]-q[0, 0]
        rows.append(dict(r, gains=gains))
    point = np.zeros(len(ARMS))
    boot = np.zeros((16000, len(ARMS)))
    rng = np.random.default_rng(8303519)
    for op, w in weights.items():
        x = np.array([r["gains"] for r in rows if r["op"] == op])
        point += w*x.mean(0)
        boot += w*x[rng.integers(len(x), size=(len(boot), len(x)))].mean(1)
    result = {a: dict(delta=point[j], interval=np.quantile(boot[:, j], [.025, .975]).tolist()) for j, a in enumerate(ARMS)}
    league.write_locked(OUT/"held.json", dict(effects=result, rows=rows))


def select():
    rows = []
    for r in data.read(OUT/"inputs.json")["matrix"]:
        games = [data.read(path(r, a)) for a in ARMS]
        assert all(all(g[k] == v for k, v in r.items()) and g["lineup"] == games[0]["lineup"]
                   and g["opp_lineup"] == games[0]["opp_lineup"] for g in games)
        y = [g["score"] for g in games]
        interaction = y[4] - y[2] - y[3] + y[1]
        rows.append(dict(**r, lineup=games[0]["lineup"], opp_lineup=games[0]["opp_lineup"],
                         scores=y+[interaction, 0.], digests=[g["digest"] for g in games]))
    weights = data.read(league.OUT/"weights.json")["weights"]
    stats = primary.ev.statistics(rows, (*ARMS, "factorial", "zero"), weights)
    v = stats["paired"]["zero/factorial"]
    interaction = dict(delta=-v["delta"], interval=[-x for x in v["interval"][::-1]])
    scores = {a: stats["scores"][a] for a in ARMS}
    panels = np.asarray(stats["panels"])[:, :len(ARMS)]
    paired = {a+"/"+b: stats["paired"][a+"/"+b] for j, a in enumerate(ARMS) for b in ARMS[:j]}
    good = (scores[BOTH] >= scores[BASE]+.01-1e-12 and scores[BOTH] > max(scores[a] for a in ARMS[1:4])+1e-12
            and np.all(panels[:, 4] >= panels[:, 0]-1e-12) and data.read(OUT/"held.json")["effects"][BOTH]["delta"] > 0)
    for r in rows:
        r["scores"] = r["scores"][:len(ARMS)]
    league.write_locked(OUT/"selection.json", dict(scores=scores, panels=panels.tolist(), paired=paired, fixtures=rows,
                        interaction=interaction, selected=BOTH if good else None))


def version(a, seed):
    dst = OUT/"versions"/f"{a}-{seed}.json"
    league.write_locked(dst, study.h.j.manifest([OUT/(a+".json"), OUT/"games-lock.json", OUT/"selection.json", OUT/"held.json"]))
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
    required = ("lock", "fit", "games", "held", "select", "screen")
    assert all((RUN/(k+".status")).read_text().strip() == "0" for k in required)
    for checks in (data.read(OUT/"inputs.json")["hashes"], data.read(OUT/"fit-lock.json"), data.read(OUT/"games-lock.json")):
        assert all(league.v1.filehash(data.ROOT/f) == h for f, h in checks.items())
    sel = data.read(OUT/"selection.json")
    weights = data.read(league.OUT/"weights.json")["weights"]
    for j, a in enumerate(ARMS):
        raw = [data.read(path(r, a)) for r in sel["fixtures"]]
        assert all(g["score"] == r["scores"][j] and g["digest"] == r["digests"][j]
                   for g, r in zip(raw, sel["fixtures"], strict=True))
        rate = sum(w*np.mean([g["score"] for g in raw if g["op"] == op]) for op, w in weights.items())
        np.testing.assert_allclose(rate, sel["scores"][a], atol=1e-12, rtol=0)
    official = primary.ev.official(sys.modules[__name__], sel["selected"], weights)
    league.write_locked(OUT/"recount.json", dict(scores=sel["scores"], official=official, status={k: 0 for k in required}))
    held_results = data.read(OUT/"held.json")["effects"]
    tr = data.read(OUT/"training.json")
    parent = data.read(study.OUT/"selection.json")
    for a in (BASE, DOWN):
        np.testing.assert_allclose(parent["scores"][a], sel["scores"][a], rtol=0, atol=1e-12)
    display = primary.ev.display
    md = ["# Training the shortlist proposer and final chooser together", "",
          f"All four learned players use both heads in battle. Only the targets and per-menu training weights change. Each uses the same {tr['eligible']} fitting games with a first disagreement, the same native continuations, and the same fixed PPO backbones. In every evaluation fixture all players receive identical six-Pokémon rosters, native BC lineups, opposing policy and simulator seeds.", "",
          "| How the two heads trained | First 128 | Second 128 | Full-game score | Change vs independent, points [95%] | Held first-decision gain, points [95%] |",
          "|---|---:|---:|---:|---:|---:|"]
    for j, (a, title) in enumerate(zip(ARMS, TITLES, strict=True)):
        delta = display(sel["paired"][a+"/"+INDEPENDENT]) if j >= 2 else "Reference" if j == 1 else "—"
        md.append(f"| {title} | {sel['panels'][0][j]:.2%} | {sel['panels'][1][j]:.2%} | {sel['scores'][a]:.2%} | {delta} | {display(held_results[a])} |")
    md += ["", f"The full-game difference-in-differences interaction was {display(sel['interaction'])} percentage points. Two-way training changed the score by {display(sel['paired'][BOTH+'/'+BASE])} points versus ordinary search and {display(sel['paired'][BOTH+'/'+DOWN])} versus passing downstream credit alone.", "",
           f"Cross-fitted provisional proposers favored the alternate menu at {tr['chooser_alternate_reach']} of {tr['chooser_baseline_reach']+tr['chooser_alternate_reach']} informative chooser boards. The chooser supplied a different terminal target on {tr['changed_downstream']} of {tr['proposer_boards']} proposer boards with equal menu weighting and on {tr['changed_two_way']} with reach weighting. The registered decision was **{sel['selected'] or 'no candidate advanced'}**.", "",
           "[Training protocol](protocol.md) · [All team assignments, seats and native fours](../"+study.NAME+"/teams.md) · [Paired full-game outcomes](selection.json) · [Held first-decision outcomes](held.json)"]
    for label, item in official.items():
        md.append(f"The {label} panel scored {item['score']:.2%} in {item['games']:,} complete games. [Exact fixtures]({label}-team-matrix.md)")
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("lock", "fit", "games", "held", "select", "screen", "report"))
    ap.add_argument("--jobs", type=int, default=32)
    a = ap.parse_args()
    data.init()
    if a.stage in ("games", "screen"):
        globals()[a.stage](a.jobs)
    else:
        globals()[a.stage]()

