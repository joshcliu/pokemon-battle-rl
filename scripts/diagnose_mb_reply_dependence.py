"""Measure what is lost when the actor receives only marginal opposing-move embeddings."""
from collections import defaultdict

import numpy as np

import train_mb_residual_reply as study

exp, data, league = study.exp, study.data, study.league
OUT = study.study.OUT
C = exp.CLASSES


def estimate(fixtures, weights, rng):
    # Each row has numerators followed by denominators. Sample whole fixtures.
    mean = np.zeros(6)
    boot = np.zeros((20000, 6))
    for op, weight in weights.items():
        per_fixture = [np.sum(v, axis=0) for (o, _), v in sorted(fixtures.items()) if o == op]
        agg = np.stack(per_fixture)
        def ratio(x):
            return x[..., :6] / np.maximum(x[..., 6:], 1)
        mean += weight * ratio(agg.sum(0))
        boot += weight * ratio(agg[rng.integers(len(agg), size=(len(boot), len(agg)))].sum(1))
    return [dict(mean=float(x), interval=np.quantile(boot[:, i], [.025, .975]).tolist()) for i, x in enumerate(mean)]


def main():
    groups = defaultdict(list)
    positions = []
    for r in data.read(OUT / "worlds.json"):
        if not r["validation"]:
            continue
        actual = data.load_gzip(exp.example_path(r))["rows"]
        for rec in data.load_gzip(study.study.collect_file(r))["rows"]:
            a, b = map(int, actual[rec["row"]]["y"])
            worlds = study.dense(rec["worlds"]).astype(float)
            q = worlds.mean(0)[:-1].reshape(C, C)
            known = q.sum()
            if known == 0:
                continue
            independent = np.outer(q.sum(1), q.sum(0)) / known
            np.testing.assert_allclose(independent.sum(0), q.sum(0))
            np.testing.assert_allclose(independent.sum(1), q.sum(1))
            tv = abs(q-independent).sum()/2
            joint_pick = int(q.argmax())
            independent_pick = int(independent.argmax())
            complete = min(a, b) >= 0
            supported = complete and q[a, b] > 1e-9
            gain = float(np.log(q[a, b] / independent[a, b])) if supported else 0.
            true = a*C+b
            hits = [complete and k == true for k in (joint_pick, independent_pick)]
            v = [tv, joint_pick != independent_pick, *hits, int(hits[0])-int(hits[1]), gain]
            groups[r["op"], r["index"]].append([*v, 1, 1, complete, complete, complete, supported])
            positions.append(dict(index=r["index"], row=rec["row"], y=[a,b], known=float(known), supported=bool(supported),
                                  joint_pick=joint_pick, independent_pick=independent_pick, probability_moved=float(tv)))
    weights = data.read(league.OUT / "weights.json")["weights"]
    metrics = dict(zip(("probability_moved", "different_top_pair", "joint_exact", "independent_exact",
                        "paired_accuracy_difference", "joint_log_likelihood_gain"),
                       estimate(groups, weights, np.random.default_rng(519724)), strict=True))
    result = dict(positions=len(positions), complete=sum(min(r["y"]) >= 0 for r in positions),
                  supported=sum(r["supported"] for r in positions), fixtures=len(groups), metrics=metrics, rows=positions)
    league.write_locked(OUT / "pair-dependence.json", result)
    def show(k, scale):
        m=metrics[k];lo,hi=m["interval"]
        return f"{scale*m['mean']:.2f} [{scale*lo:.2f}, {scale*hi:.2f}]"
    lines = ["# What an allied actor loses when it sees only the opponent’s marginals", "",
        f"On {len(positions)} held-out searched positions from {len(groups)} fixtures, we compared the incumbent’s joint distribution over visible opposing moves and targets to the product of its two slot marginals. The alternative preserves both marginals, the mass on known orders, and the input available to the existing belief-PPO action head. The replayed game, hidden-world samples and model weights are identical. All estimates use the frozen league opponent weights. Intervals resample entire fixtures within opponent.", "",
        "| Quantity | Estimate [95%] |", "|---|---:|",
        f"| Probability mass redistributed, percentage points | {show('probability_moved',100)} |",
        f"| Positions where the most likely opposing pair changed, % | {show('different_top_pair',100)} |",
        f"| Exact-pair accuracy, joint, % | {show('joint_exact',100)} |",
        f"| Exact-pair accuracy, independent marginals, % | {show('independent_exact',100)} |",
        f"| Paired accuracy difference, percentage points | {show('paired_accuracy_difference',100)} |",
        f"| Joint minus independent observed log probability, nats | {show('joint_log_likelihood_gain',1)} |", "",
        f"Accuracy uses all {result['complete']} turns with both actions publicly revealed. The log-probability comparison conditions on the {result['supported']} such turns where the joint model assigned positive mass to the observed pair. The independent distribution can assign probability to pairs that cannot be executed together. This is a forecast diagnostic. Full-game play determines whether adding this information helps PPO.", "",
        "[Per-turn outcomes](pair-dependence.json) · [Roster matrix and simulation seeds](inputs.json)"]
    (OUT / "pair-dependence.md").write_text("\n".join(lines)+"\n")
    print(metrics, flush=True)


if __name__ == "__main__":
    data.init()
    main()

