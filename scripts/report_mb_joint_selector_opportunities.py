"""Locate usable final-choice credit on independently seeded native endings."""
from collections import Counter

import numpy as np

import mb_shared_rollout_credit as shared

p = shared.prior
data, league = p.data, p.league


def summarize(rows, weights):
    rng = np.random.default_rng(7175321)
    fields = ("public_choice", "first_three", "all_training", "always_switch")
    estimate = np.zeros(len(fields))
    samples = np.zeros((16000, len(fields)))
    for op, weight in weights.items():
        values = np.array([[b[key] for key in fields] for b in rows if b["op"] == op])
        estimate += weight * values.mean(axis=0)
        samples += weight * values[rng.integers(len(values), size=(len(samples), len(values)))].mean(axis=1)
    return {key: dict(delta=estimate[i], interval=np.quantile(samples[:, i], [.025, .975]).tolist())
            for i, key in enumerate(fields)}


def main():
    rows = []
    for fixture in data.read(p.OUT / "inputs.json")["training"]:
        i, k = fixture["index"], fixture["seed"]
        board = data.load_gzip(p.broad.fit_board(i))
        model = data.read(p.modelpath(p.DEEP, k))
        j = int((p.pilot.old.LOG_PRIOR + board["p"] @ np.asarray(model["proposal"], np.float32)).argmax())
        allowed = board["actions"][j][0] != board["actions"][j][1]
        switched = bool(allowed and p.previous.KEEP[1] + board["c"][j] @ np.asarray(model["chooser"], np.float32) > p.previous.KEEP[0])
        training = data.read(p.targets(i))
        held = [data.read(p.drawpath(i, d)) for d in p.HOLD]
        assert training["digest"] == board["digest"]
        assert all(d["digest"] == board["digest"] and d["draw"] >= len(training["draws"]) for d in held)
        effects = np.diff(np.asarray(training["draws"])[:, j, :], axis=1).ravel()
        effect = np.diff(np.array([d["scores"] for d in held])[:, j, :], axis=1).mean()
        if not allowed:
            assert not effects.any() and effect == 0
        rows.append(dict(index=i, seed=k, op=fixture["op"], shortlist=j, eligible=allowed, override=switched,
                         positive_training=bool(effects.mean() > 0), positive_held=bool(effect > 0),
                         negative_held=bool(effect < 0), public_choice=float(effect * switched),
                         first_three=float(effect * (effects[:3].mean() > 0)),
                         all_training=float(effect * (effects.mean() > 0)), always_switch=float(effect)))
    assert len(rows) == 64
    weights = data.read(league.OUT / "weights.json")["weights"]
    counts = {key: sum(b[key] for b in rows) for key in
              ("eligible", "override", "positive_training", "positive_held", "negative_held")}
    doc = dict(boards=rows, counts=counts, effects=summarize(rows, weights))
    result = data.read(p.OUT / "selection.json")
    a, b = p.ARMS.index(p.DEEP), p.ARMS.index(p.PROPOSER)
    counts = Counter()
    for game in result["fixtures"]:
        counts.update({key: game["audits"][a].get(key, 0) for key in
                       ("offers", "proposal_changes", "changes_available", "overrides")})
        counts["different_transcript"] += game["digests"][a] != game["digests"][b]
        counts["different_outcome"] += game["scores"][a] != game["scores"][b]
    doc["games"] = dict(counts)
    league.write_locked(p.OUT / "selector-opportunities.json", doc)
    print(doc["counts"], doc["effects"], doc["games"], flush=True)


if __name__ == "__main__":
    main()

