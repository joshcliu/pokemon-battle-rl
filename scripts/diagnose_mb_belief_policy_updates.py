"""Measure what search-score PPO learned on independent, matched terminal continuations."""
import argparse
from functools import lru_cache

import numpy as np
import torch

import mb_belief_actor_play as play

net, exp, actor, data, league = play.net, play.exp, play.actor, play.data, play.league
FOLDER = exp.OUT / "branch-learning"


def cache(index):
    return exp.RUN / "validation-roots" / f"{index}.pkl.gz"


@torch.no_grad()
def reconstruct(index):
    if cache(index).exists():
        return
    root = actor.study.root(index)
    assert root["validation"]
    seed = root["seed"]
    matchup = data.Match(independent=True)
    league.league_opponent(matchup, root["op"], root["own"], root["foe"])
    original = data.load_gzip(actor.rootfile(index))
    boards = []
    try:
        for key, saved in root["boards"].items():
            matchup.reset(root["own"], root["foe"], root["sim"], root["seat"], preview="native")
            assert (matchup.lineup, matchup.opponent.lineup) == (root["lineup"], root["opp_lineup"])
            for step in saved["prefix"]:
                matchup.battle.step(step["choices"])
            assert actor.study.cross.replay.observation(matchup) == saved["digest"]
            frame = original[key][seed]
            np.testing.assert_array_equal(frame["obs"], matchup.obs()["observation"])
            info, _ = exp.information(matchup)
            state = net.boards(seed, [frame["obs"]], [info])[0]
            scores = np.asarray(saved["scores"])
            assert frame["pairs"].tolist() == saved["actions"] and saved["actions"][0] == saved["original"]
            state.update(actions=frame["pairs"].astype(np.int64), mechanics=frame["phi"],
                         base=((scores-scores.max()) / exp.TEMP).astype(np.float32))
            boards.append(dict(index=index, key=key, seed=seed, op=root["op"], own=root["own"], foe=root["foe"],
                               lineup=root["lineup"], opp_lineup=root["opp_lineup"], turn=saved["turn"], state=state))
    finally:
        matchup.battle.close()
    data.save_gzip(cache(index), boards)


def fixtures():
    return [r["index"] for r in data.read(actor.study.OUT / "matrix.json") if r["validation"] and r["boards"]]


@torch.no_grad()
def measure(update):
    bank = data.read(actor.breadth.base.source.OUT / "natural.json")["outcomes"]
    rows = [r for i in fixtures() for r in data.load_gzip(cache(i))]
    measured = []
    for seed in data.SEEDS:
        group = [r for r in rows if r["seed"] == seed]
        batch = net.batch([r["state"] for r in group])
        baseline = batch["base"].double().softmax(-1).numpy()
        distributions = {}
        masks = {}
        for arm in exp.ARMS:
            model = net.frozen(seed, arm, update)
            for use, dest in ((arm != exp.ARMS[0], distributions), (False, masks)):
                logits, _, _ = model(batch, use)
                dest[arm] = logits.double().softmax(-1).numpy()
        for j, r in enumerate(group):
            outcomes = np.array(bank[f"{r['index']}-{r['key']}"])
            assert outcomes.shape == (8, 4) and np.isin(outcomes, [0., .5, 1.]).all()
            q = outcomes.mean(0)
            p = baseline[j]
            assert p.argmax() == 0
            details = {}
            for arm in exp.ARMS:
                a = distributions[arm][j]
                masked = masks[arm][j]
                k = int(a.argmax())
                details[arm] = dict(probabilities=a.tolist(), greedy=k, metrics=[
                    float((a-p) @ q), float(q[k] - q[0]), float(k != 0), float(abs(a-p).sum()/2),
                    float(abs(a-masked).sum()/2), float(k != masked.argmax())])
            measured.append(dict(**{k:v for k,v in r.items() if k != "state"}, actions=r["state"]["actions"].tolist(),
                                 baseline=p.tolist(), outcomes=outcomes.tolist(), arms=details))
    keys = ("sampled_gain", "greedy_gain", "changed", "moved_mass", "belief_mass", "belief_greedy_change")
    metrics = {}
    for arm in exp.ARMS:
        items = [dict(index=r["index"], op=r["op"], v=r["arms"][arm]["metrics"]) for r in measured]
        metrics[arm] = dict(zip(keys, actor.breadth.payoff.paired(items), strict=True))
    league.write_locked(FOLDER / f"step-{update}.json", dict(positions=len(measured), fixtures=len(fixtures()),
                         update=update, metrics=metrics, fixtures_and_orders=measured))
    print(update, {a: metrics[a]["sampled_gain"]["mean"] for a in exp.ARMS}, flush=True)


def report():
    rows = [data.read(FOLDER / f"step-{u}.json") for u in range(1, exp.UPDATES+1)]
    final = rows[-1]
    lines = ["# What PPO changed in the choice of the two allied moves", "",
        f"All checkpoints were tested on the same {final['positions']} held-out boards from {final['fixtures']} fixtures against the two frozen champions. On each board, four commands have eight matched continuations to the end of battle. The incumbent played after the first command. For this diagnostic, each policy chose among those four commands. The full-game evaluation uses the usual eight candidates.", "",
        "| PPO update | Terminal PPO gain | Belief PPO gain | Paired belief PPO gain |", "|---:|---:|---:|---:|"]
    for r in rows:
        vals = [r["metrics"][a]["sampled_gain"]["mean"] for a in exp.ARMS]
        lines.append(f"| {r['update']} | " + " | ".join(f"{100*v:+.2f} pp" for v in vals) + " |")
    lines += ["", "| Final checkpoint | Greedy moves changed | Greedy branch gain, points [95%] | Probability mass moved | Mass moved by masking the reply embedding |",
              "|---|---:|---:|---:|---:|"]
    for a, name in zip(exp.ARMS, ("Terminal PPO", "Belief PPO", "Paired belief PPO"), strict=True):
        m = final["metrics"][a]
        g = m["greedy_gain"]
        lines.append(f"| {name} | {m['changed']['mean']:.1%} | {100*g['mean']:+.2f} [{100*g['interval'][0]:+.2f}, {100*g['interval'][1]:+.2f}] | {m['moved_mass']['mean']:.2%} | {m['belief_mass']['mean']:.2%} |")
    lines += ["", "The learning curve measures expected win credit under the sampled action probabilities. Greedy gain uses the deployed decision rule. Masking sets only the expected opposing-command embedding to zero while preserving the board, candidate orders, scores and checkpoint. This measures sensitivity to that input. The paired intervals resample whole fixtures within champion and condition on these eight observed draws.", "", "[Full-game results](README.md) · [All action probabilities, teams, lineups and terminal outcomes](branch-learning/)"]
    (exp.OUT / "branch-learning.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("roots", "measure", "report"))
    p.add_argument("--update", type=int, choices=range(1, exp.UPDATES + 1))
    a = p.parse_args()
    data.init()
    if a.stage == "roots":
        exp.pool(reconstruct, fixtures(), 12)
    elif a.stage == "measure":
        measure(a.update)
    else:
        report()

