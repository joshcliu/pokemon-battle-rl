"""Check whether the out-of-fold critic's favorite move delivered its forecast gain."""
import numpy as np
import torch

import train_mb_neural_move_critic as train


def main():
    menus = train.load_menus()
    fitted = train.data.read(train.OUT / "training.json")
    predictions, folds = train.crossfit_rewards(menus)
    assert folds == fitted["folds"]
    rows = []
    with train.parent.training.locations():
        for i, fixture in enumerate(menus.rows):
            board = train.data.load_gzip(train.full.boardpath(fixture["index"]))
            assert board["menus"][0]["safe"]
            menu = int(np.flatnonzero(menus.board == i)[0])
            q = predictions[menu]
            action = int(q.argmax())
            if q[action] - q[0] <= 0.01:
                action = 0
            actual = menus.target[menu]
            rows.append(dict(index=fixture["index"], seed=fixture["seed"], op=fixture["op"],
                             action=action, predicted=float(q[action] - q[0]),
                             observed=float(actual[action] - actual[0])))
    rng = np.random.default_rng(897045)
    weights = train.data.read(train.league.OUT / "weights.json")["weights"]
    point = np.zeros(3)
    samples = np.zeros((16000, 3))
    for op, weight in weights.items():
        for seed in train.data.SEEDS:
            cell = [r for r in rows if r["op"] == op and r["seed"] == seed]
            values = np.array([[r["predicted"], r["observed"], r["predicted"] - r["observed"]]
                               for r in cell])
            mass = weight / len(train.data.SEEDS)
            point += mass * values.mean(0)
            draws = rng.integers(len(cell), size=(len(samples), len(cell)))
            samples += mass * values[draws].mean(1)
    intervals = np.quantile(samples, [.025, .975], axis=0)
    keys = ("forecast", "observed", "optimism")
    summary = {k: dict(delta=float(point[j]), interval=intervals[:, j].tolist())
               for j, k in enumerate(keys)}
    changed = sum(r["action"] != 0 for r in rows)
    train.league.write_locked(train.OUT / "ranking.json", dict(changed=changed, effects=summary, rows=rows))
    display = train.full.primary.ev.display
    lines = ["# Does the critic recognize a better move?", "",
             f"On {len(rows)} roster-excluded positions, the point critic selected an alternative on {changed} incumbent menus. It picked the highest predicted terminal score with a one-point minimum gain. Each alternative and the original move had three matched endings, all with the same subsequent policy.", "",
             "| Difference after one move | Points [paired 95%] |", "|---|---:|"]
    for key, label in zip(keys, ("Predicted gain", "Observed gain", "Prediction minus observation"), strict=True):
        lines.append(f"| {label} | {display(summary[key])} |")
    lines += ["", "Each board supplied one observation. The intervals resample boards within opponent and checkpoint seed. The full-game player adds a bootstrap uncertainty penalty, uses the independent proposer, and makes repeated decisions from preview.", "",
              "[Full-game comparison](README.md) · [Decisions and paired outcomes](ranking.json)"]
    (train.OUT / "ranking.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:9]), flush=True)


if __name__ == "__main__":
    train.data.init()
    torch.set_num_threads(1)
    main()

