"""Estimate repeatable partner credit on independent rollout draws and inspect full-game changes."""
from collections import defaultdict
from pathlib import Path

import numpy as np

import train_mb_wide_partner_credit as train

study, data, league = train.study, train.data, train.league


def first_best(values):
    return int(np.flatnonzero(values >= np.max(values) - 1.e-12)[0])


def decisions(scores):
    grid = scores.reshape(2, 2)
    additive = first_best(grid.mean(1)) * 2 + first_best(grid.mean(0))
    return additive, first_best(scores)


def switch_signs(scores):
    grid = scores.reshape(2, 2)
    return np.sign(np.stack((grid[1] - grid[0], grid[:, 1] - grid[:, 0])))


def split_board(row):
    halves = [part.mean(0) for part in np.split(row["ys"], 2)]
    gains, comparisons = [], []
    for estimation, evaluation in (halves, halves[::-1]):
        additive, joint = decisions(estimation)
        gains.append([evaluation[additive]-evaluation[0], evaluation[joint]-evaluation[0], evaluation[joint]-evaluation[additive]])
        a, b = switch_signs(estimation), switch_signs(evaluation)
        reversal = np.prod(a, axis=1) < 0
        comparisons.append([int(reversal.sum()), int((reversal & (a==b).all(1)).sum()), int(additive!=joint)])
    signs = np.array([1,-1,-1,1])
    return dict(index=row["index"], op=row["op"], key=row["key"], gains=np.mean(gains,0).tolist(),
                comparisons=np.sum(comparisons,0).tolist(), interaction=[float(x@signs) for x in halves])


def contrast(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["op"],row["index"]].append(row["gains"])
    rng = np.random.default_rng(62097514)
    score, draws = np.zeros(3), np.zeros((20000, 3))
    for op in study.CHAMPIONS:
        fixtures = np.asarray([np.mean(v,0) for (o,_),v in grouped.items() if o==op])
        score += fixtures.mean(0)/2
        draws += fixtures[rng.integers(len(fixtures),size=(len(draws),len(fixtures)))].mean(1)/2
    interactions = np.array([r["interaction"] for r in rows])
    return dict(boards=len(rows),fixtures=len(grouped),mean=score.tolist(),
                interval=np.quantile(draws,[.025,.975],axis=0).T.tolist(),
                counts=np.sum([r["comparisons"] for r in rows],0).tolist(),
                interaction_corr=float(np.corrcoef(interactions.T)[0,1]), rows=rows)


def changed_games(selection):
    broad = selection["order"].index("widepartnerjoint")
    reversals = []
    for row in selection["fixtures"]:
        d = row["decisions"][broad]
        score, parent = row["scores"][broad], row["scores"][0]
        if score == parent:
            continue
        # The first actor deviation in the challenger path precedes all diverging outcomes.
        assert "first_change" in d
        reversals.append({k:row[k] for k in ("index","direction","op","own","foe","seed","sim","seat","lineup","opp_lineup")} |
                         dict(parent=parent,challenger=score,first_change=d["first_change"]))
    return reversals


def report():
    fitting = [r for r in train.training_rows() if r["draws"]==8]
    held = train.held_rows()
    groups = {"nested fitting boards":fitting, "roster-disjoint boards":held}
    analyses = {}
    for name, rows in groups.items():
        assert all(r["ys"].shape==(8,4) for r in rows)
        analyses[name] = contrast([split_board(r) for r in rows])
    selection = data.read(study.OUT/"selection.json")
    games = changed_games(selection)
    league.write_locked(study.OUT/"credit-reliability.json",dict(analyses=analyses,changed_games=games))
    md = ["# Can independent continuations reproduce a partner-dependent advantage?", "",
          "On each board, use four matched draws per command to select the best move for each ally after averaging over the partner, or select the best of all four move pairs directly. Score both selections on the other four draws and then swap the halves. Ties favor the incumbent, followed by the archived command order. Differences in the table are terminal win-score points. Intervals resample whole fixtures separately within champion.", "",
          "| Boards | Positions / fixtures | Additive choice vs incumbent | Joint choice vs incumbent | Joint minus additive, paired 95% interval | Strict reversals repeated / found |",
          "|---|---:|---:|---:|---:|---:|"]
    for name,r in analyses.items():
        a,j,d = 100*np.array(r["mean"])
        lo,hi = 100*np.array(r["interval"][2])
        found, repeated, _ = r["counts"]
        md.append(f"| {name.capitalize()} | {r['boards']} / {r['fixtures']} | {a:+.2f} | {j:+.2f} | {d:+.2f} [{lo:+.2f}, {hi:+.2f}] | {repeated} / {found} |")
    md += ["", "A strict reversal means that an ally preferred opposite moves under the two partner commands. Repetition requires both signs to recur on the independent half. Counts include both allies and both splits. These comparisons reuse the same board for selection and evaluation and measure signal available to training.", "",
           "## Full games changed by the 512-board partner model", ""]
    if games:
        md += [f"The broad partner model improved {sum(g['challenger']>g['parent'] for g in games)} game outcomes and worsened {sum(g['challenger']<g['parent'] for g in games)} versus the incumbent. The examples below use the first fixture in file order for each available direction of change. Later decisions and battle randomness can also contribute to the result.", ""]
        for up in (True,False):
            example = next((g for g in games if (g["challenger"]>g["parent"])==up),None)
            if example:
                c=example["first_change"]
                md.append(f"- {Path(example['own']).stem} against {Path(example['foe']).stem}, {example['op']}, seed {example['seed']}, game {example['sim']}. On turn {c['turn']}, the incumbent chose `{c['old']}` and the challenger chose `{c['new']}`. The terminal score went from {example['parent']:g} to {example['challenger']:g}.")
    else:
        md.append("All 128 paired games had the same terminal outcome.")
    md+=["", "[All board-level estimates and changed games](credit-reliability.json) · [Full-game team matrix](team-matrix.md) · [Main result](README.md)"]
    (study.OUT/"credit-reliability.md").write_text("\n".join(md)+"\n")


if __name__=="__main__":
    data.init()
    report()

