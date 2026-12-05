"""Compare joint-order choices on independent draws at the 40 held-out paired positions."""
from itertools import combinations

import numpy as np

import mb_visited_transformer_data as data


def cross_validate(outcomes, actions, scores):
    # All ties retain the highest original search score. Scores and the allowable actions
    # are known at decision time, before either half's terminal outcomes are observed.
    rank = np.argsort(-scores, kind="stable")
    parent = rank[0]
    n_slots = (actions != actions[parent]).sum(axis=1)
    assert outcomes.shape == (4, len(rank))
    estimates = {}
    for name, eligible in (("all", rank), ("one_ally", rank[n_slots[rank] <= 1]),
                           ("both_allies", rank[n_slots[rank] != 1])):
        folds = []
        for train in combinations(range(4), 2):
            test = [i for i in range(4) if i not in train]
            wins = outcomes[list(train)][:, eligible].mean(axis=0)
            choice = int(eligible[wins.argmax()])
            gain = (outcomes[test, choice] - outcomes[test, parent]).mean()
            folds.append(dict(choose_on=list(train), pick=choice, scored_gain=float(gain),
                              slots_changed=int(n_slots[choice])))
        estimates[name] = dict(candidates=len(eligible), gain=np.mean([f["scored_gain"] for f in folds]).item(),
                               changes=np.mean([f["slots_changed"] > 0 for f in folds]).item(), folds=folds)
    return dict(parent=int(parent), estimates=estimates)


def summary(rows, weights):
    names = ("sampled_all", "searched_all", "searched_minus_sampled", "searched_one_ally",
             "searched_both_allies", "searched_all_minus_one_ally", "searched_all_changes")
    point = np.zeros(len(names))
    reps = np.zeros((20000, len(names)))
    rng = np.random.default_rng(719256)
    by_opponent = {}
    for opponent, w in weights.items():
        xs = []
        for row in rows:
            if row["op"] != opponent:
                continue
            a = row["sampled"]["estimates"]
            b = row["searched"]["estimates"]
            x, y = a["all"]["gain"], b["all"]["gain"]
            xs.append([x, y, y-x, b["one_ally"]["gain"], b["both_allies"]["gain"],
                       y - b["one_ally"]["gain"], b["all"]["changes"]])
        x = np.asarray(xs)
        by_opponent[opponent] = dict(positions=len(x), estimates=dict(zip(names, x.mean(0).tolist(), strict=True)))
        point += w*x.mean(0)
        reps += w*x[rng.integers(0, len(x), (len(reps), len(x)))].mean(1)
    metrics = {name: dict(estimate=point[i].item(), paired_95=np.quantile(reps[:, i], [.025, .975]).tolist())
               for i, name in enumerate(names)}
    return dict(metrics=metrics, by_opponent=by_opponent)


def main():
    bank = data.read(data.OUT/"data.json")
    weights = data.read(data.league.OUT/"weights.json")["weights"]
    rows = []
    for row in bank["fixtures"]:
        if not row["validation"]:
            continue
        root = data.load_root(row["index"])
        audit = {k: row[k] for k in ("index", "seed", "sim", "seat", "op", "own", "foe", "lineup", "opp_lineup")}
        for source in data.PATHS:
            board = root["paths"][source]
            y = np.asarray(row[source]["outcomes"])
            result = cross_validate(y, board["actions"], board["base"])
            audit[source] = {**result, "orders": board["orders"], "turn": board["turn"]}
        rows.append(audit)
    assert len(rows) == 40 and len({row["sim"] for row in rows}) == 40
    result = summary(rows, weights)
    data.league.v1.save(data.OUT/"teacher.json", dict(**result, fixtures=rows, inputs={
        "data": data.league.v1.filehash(data.OUT/"data.json"), "draws": 4, "splits": 6,
        "bootstrap": "positions within opponent, with both trajectories kept together"}))
    print(result["metrics"], flush=True)


if __name__ == "__main__":
    main()

