"""Separate changes in either ally's preferences from changes in how they are paired."""
from itertools import combinations
from pathlib import Path

import numpy as np

import diagnose_mb_joint_actor_updates as curves


study = curves.study


def evaluate(prob, table):
    independent = np.outer(prob.sum(axis=1), prob.sum(axis=0))
    marginal_value = float(np.sum(independent * table))
    pair_value = float(np.sum((prob - independent) * table))
    assert np.isclose(marginal_value + pair_value, np.sum(prob * table))
    return np.array([marginal_value, pair_value])


def best(values, prior):
    # Break equal empirical returns with the original actor as a common fixed preference.
    tied = np.isclose(values, values.max(), rtol=0, atol=1e-12)
    return np.where(tied, prior, -np.inf).argmax()


def test_split(draws, prior):
    joint_gain = []
    disagree = []
    independent_reversal = []
    interaction_contrast = np.array([[1,-1],[-1,1]])
    for fit in combinations(range(len(draws)), 4):
        held = [i for i in range(len(draws)) if i not in fit]
        train = draws[list(fit)].mean(0)
        test = draws[held].mean(0)
        additive = train.mean(axis=0)[None, :] + train.mean(axis=1)[:, None] - train.mean()
        j, k = best(train, prior), best(additive, prior)
        joint_gain.append(test.flat[j] - test.flat[k])
        disagree.append(float(j != k))
        first = np.sum(train * interaction_contrast)
        other = np.sum(test * interaction_contrast)
        if first:
            independent_reversal.append(float(np.sign(first) == np.sign(other)))
    return dict(held_gain=float(np.mean(joint_gain)), changed_pair=float(np.mean(disagree)),
                direction_repeated=float(np.mean(independent_reversal)) if independent_reversal else None)


def run():
    root = study.OUT
    bank = study.data.read(study.breadth.base.source.OUT / "natural.json")["outcomes"]
    steps = []
    for u in range(1, study.UPDATES + 1):
        source = study.data.read(root / "learning" / f"update-{u}.json")
        rows = []
        for row in source["rows"]:
            order = curves.crossed_indices(row["actions"])
            if order is None:
                continue
            measured = np.asarray(bank[f"{row['index']}-{row['key']}"])[:, order].reshape(-1,2,2)
            arms = row["arms"]
            table = measured.mean(0)
            prior = np.array(arms["initial"]["probabilities"])[order].reshape(2,2)
            initial = evaluate(prior, table)
            effects = []
            for arm in study.ARMS:
                prob = np.array(arms[arm]["probabilities"])[order].reshape(2,2)
                effect = evaluate(prob, table) - initial
                assert np.isclose(effect.sum(), arms[arm]["sampled_value"] - arms["initial"]["sampled_value"])
                effects.extend(effect.tolist())
            rec = dict(index=row["index"], key=row["key"], seed=row["seed"], op=row["op"], own=row["own"],
                       foe=row["foe"], cells=[row["actions"][i] for i in order], marginal_and_pair=effects)
            if u == 1:
                rec.update(test_split(measured, prior))
                rec["initial_peak"] = float(prior.max())
            rows.append(rec)
        def summarize(keys):
            values = [dict(index=r["index"], op=r["op"], v=[r[k] for k in keys]) for r in rows]
            return dict(zip(keys, study.breadth.payoff.paired(values), strict=True))
        metrics = study.breadth.payoff.paired([dict(index=r["index"], op=r["op"], v=r["marginal_and_pair"]) for r in rows])
        cells = {arm:dict(marginals=metrics[2*k], dependence=metrics[2*k+1]) for k,arm in enumerate(study.ARMS)}
        s = dict(update=u, metrics=cells, fixtures=rows)
        if u == 1:
            s["split_evidence"] = summarize(["held_gain","changed_pair","initial_peak"])
        steps.append(s)
    study.league.write_locked(root / "partner-credit.json",dict(stages=steps))
    experiment = steps[0]["split_evidence"]
    h = experiment["held_gain"]
    fmt = lambda z:f"{100*z['mean']:+.3f} [{100*z['interval'][0]:+.3f}, {100*z['interval'][1]:+.3f}]"
    lines = ["# Did PPO learn better individual moves or better combinations?", "",
             f"Each of the {len(steps[0]['fixtures'])} held-out positions has a complete two-by-two set of legal allied commands. For each checkpoint, we kept each ally's two probabilities fixed and multiplied them to get an independent distribution. The difference between the real joint distribution and that independent distribution isolates dependence between the two choices. Weighting by measured terminal wins makes the two terms add up to the actor's change in expected branch win rate.", "",
             "| Training | Gain from changed individual probabilities, points [paired 95%] | Gain from changed dependence, points [paired 95%] |",
             "|---|---:|---:|"]
    for key, name in zip(study.ARMS, ("Equal-budget terminal PPO","PPO with paired returns","Short terminal PPO"), strict=True):
        r = steps[-1]["metrics"][key]
        lines.append(f"| {name} | {fmt(r['marginals'])} | {fmt(r['dependence'])} |")
    lines.extend(["",f"The starting actor put a mean of {experiment['initial_peak']['mean']:.1%} probability on its most likely command pair within these four options. In a separate check, we fitted joint and additive action values on four terminal draws and compared their choices on the other four. Across all 70 splits, allowing a partner interaction changed the chosen pair {experiment['changed_pair']['mean']:.1%} of the time. Its out-of-sample win-score gain was {fmt(h)} percentage points.",
                  "", "All comparisons share terminal randomness and use the incumbent for later moves. The intervals resample whole fixtures within each of the two archived opponents. These conditional move comparisons complement the five-opponent full-game evaluation.",
                  "", "[Per-position decomposition, all four checkpoints and exact team pairs](partner-credit.json) · [Learning curves](learning.md) · [Full-game results](README.md)"])
    (root / "partner-credit.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines),flush=True)


if __name__ == "__main__":
    run()

