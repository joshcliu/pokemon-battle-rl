"""Relate PPO movement on unseen positions to terminal returns for the same legal moves."""
import argparse
import itertools

import numpy as np
import torch

import mb_natural_actor_ppo as study


def crossed_indices(actions):
    left, right = [sorted(set(slot)) for slot in zip(*actions, strict=True)]
    if len(left) != 2 or len(right) != 2:
        return None
    positions = {tuple(a): i for i, a in enumerate(actions)}
    return [positions[pair] for pair in itertools.product(left, right)]


@torch.no_grad()
def measure(update):
    assert all(study.ckpt(s, a, update).is_file() for s in study.data.SEEDS for a in study.ARMS)
    bank = study.data.read(study.breadth.base.source.OUT / "natural.json")["outcomes"]
    stats = []
    for fixture in study.data.read(study.study.OUT / "matrix.json"):
        if not fixture["validation"] or not fixture["boards"]:
            continue
        index, seed = fixture["index"], fixture["seed"]
        for key, frames in study.data.load_gzip(study.rootfile(index)).items():
            f = frames[seed]
            actions = f["pairs"].tolist()
            assert len(set(map(tuple, actions))) == 4
            y = np.array(bank[f"{index}-{key}"])
            assert y.shape == (8, 4) and np.isin(y, [0, .5, 1]).all()
            mean = y.mean(axis=0)
            crossed = crossed_indices(actions)
            record = dict(index=index, key=key, seed=seed, op=fixture["op"], actions=actions,
                          own=fixture["own"], foe=fixture["foe"], measured_returns=mean.tolist())
            by_arm = {}
            for arm, step in [("initial", 0), *((a, update) for a in study.ARMS)]:
                model = study.frozen(seed, study.ARMS[0] if step == 0 else arm, step)
                z, _ = model([f])
                logits = z[0].double().numpy() / study.TEMP
                p = z[0].double().div(study.TEMP).softmax(0).numpy()
                k = int(p.argmax())
                by_arm[arm] = dict(probabilities=p.tolist(), greedy=k, sampled_value=float(p @ mean),
                                   greedy_value=float(mean[k]), log_odds=None)
                if crossed:
                    a, b, c, d = crossed
                    by_arm[arm]["log_odds"] = float(logits[a] - logits[b] - logits[c] + logits[d])
            record["arms"] = by_arm
            stats.append(record)
    # Equal weight to each of the two archived strong opponents and each fixture within opponent.
    def summarize(metric):
        rows = []
        for r in stats:
            base = r["arms"]["initial"]
            changes = []
            for arm in study.ARMS:
                m = r["arms"][arm]
                if metric == "total_variation":
                    diff = .5 * np.abs(np.array(m["probabilities"]) - base["probabilities"]).sum()
                elif metric == "changed_greedy":
                    diff = float(m["greedy"] != base["greedy"])
                elif metric == "interaction_shift":
                    if base["log_odds"] is None:
                        break
                    diff = abs(m["log_odds"] - base["log_odds"])
                else:
                    diff = m[metric] - base[metric]
                changes.append(diff)
            if changes:
                rows.append(dict(index=r["index"], op=r["op"], v=changes))
        if set(r["op"] for r in rows) != set(study.league.OPPONENTS[-2:]):
            return None
        return dict(zip(study.ARMS, study.breadth.payoff.paired(rows), strict=True))
    metrics = {k: summarize(k) for k in ("sampled_value", "greedy_value", "changed_greedy", "total_variation", "interaction_shift")}
    result = dict(update=update, positions=len(stats), fixtures=len({r["index"] for r in stats}),
                  crossed=sum(r["arms"]["initial"]["log_odds"] is not None for r in stats), metrics=metrics, rows=stats)
    study.league.write_locked(study.OUT / "learning" / f"update-{update}.json", result)
    print(update, result["positions"], metrics["sampled_value"], flush=True)


def report():
    results = [study.data.read(study.OUT / "learning" / f"update-{u}.json") for u in range(1, study.UPDATES + 1)]
    first = results[0]
    lines = ["# Did the PPO updates move probability toward winning move pairs?", "",
             f"At each checkpoint, we scored the same four legal commands on {first['positions']} positions drawn from {first['fixtures']} held-out fixtures against the two archived champions. Each command had eight matched continuations to the end of battle. We conditioned the proposal on these four moves at its training temperature. The value below is the change in expected branch win score from sampling that proposal, with equal weight per opponent and fixture. The incumbent played every continuation after the measured command.", "",
             "| PPO update | Terminal PPO, points | PPO with paired returns, points | Short PPO, points |",
             "|---:|---:|---:|---:|"]
    for r in results:
        values = [r["metrics"]["sampled_value"][a]["mean"] * 100 for a in study.ARMS]
        lines.append(f"| {r['update']} | " + " | ".join(f"{v:+.2f}" for v in values) + " |")
    lines += ["", "## Final checkpoint", "",
              "| Training | Change in sampled branch win score, points [paired 95%] | Greedy decisions changed | Probability mass moved |",
              "|---|---:|---:|---:|"]
    for name, arm in zip(("Equal-budget terminal PPO", "PPO with paired returns", "Short terminal PPO"), study.ARMS, strict=True):
        m = results[-1]["metrics"]
        estimate = m["sampled_value"][arm]
        lo, hi = estimate["interval"]
        lines.append(f"| {name} | {100*estimate['mean']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] | {m['changed_greedy'][arm]['mean']:.1%} | {m['total_variation'][arm]['mean']:.1%} |")
    lines += ["", "Probability mass moved is the total variation distance from the starting actor. Intervals resample whole fixtures within opponent, conditional on the observed draws and four trained seeds. Full-game evaluation starts at preview and allows the actor to change every turn.",
              "", "[Full-game results](README.md) · [Per-update probabilities, teams and measured returns](learning/)"]
    (study.OUT / "learning.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--update", type=int, choices=range(1, study.UPDATES + 1))
    args = parser.parse_args()
    study.data.init()
    if args.update:
        measure(args.update)
    else:
        report()

