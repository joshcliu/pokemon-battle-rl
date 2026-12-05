"""Compare neural move ranking and critic-reward policy improvement in full games."""
import argparse
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np

import train_mb_neural_move_critic as critic

parent, data, study, league = critic.parent, critic.data, critic.study, critic.league
OUT, RUN = critic.OUT, critic.RUN
BASE, LINEAR, DIRECT, POLICY = parent.BASE, parent.IND, critic.DIRECT, critic.POLICY
ARMS = (BASE, LINEAR, DIRECT, POLICY)
PARITY = "linear-parity"
TITLES = {BASE: "Ordinary search", LINEAR: "Independent linear chooser",
          DIRECT: "Neural critic ranks moves", POLICY: "Policy trained with critic rewards"}


@lru_cache(maxsize=1)
def linear_parameters():
    saved = data.read(parent.OUT / (LINEAR + ".json"))
    return np.asarray(saved["proposer"]), np.asarray(saved["chooser"])


def policy(seed, arm, own, foe, audit):
    proposer, linear = linear_parameters()
    player = study.Player(seed, own, foe, audit)
    models = None if arm == PARITY else critic.networks(arm)

    def act(match, view, raw):
        def route(x):
            return critic.full.proposer_pick(dict(alternate=True, x=x), proposer)
        rec, menu = critic.full.search(player, seed, match, view, raw, route)
        if arm == PARITY:
            picked = critic.full.chooser_pick(menu, linear)
        else:
            picked = critic.choose(models, arm, rec["proposal"], menu)
        for key, value in (("alternate_menu", rec["used"]), ("fitted_chooser", menu["safe"]),
                           ("changed_move", picked != 0)):
            audit[key] = audit.get(key, 0) + int(value)
        return menu["actions"][picked]
    return act


def path(row, arm):
    if arm in (BASE, LINEAR):
        return parent.path(row, arm)
    return RUN / "games" / arm / f"{row['index']}-{row['direction']}.json"


def game(job):
    runner = study.s.old.exp.games
    with patch.object(runner, "RUN", RUN), patch.object(runner, "policy", policy):
        runner.game(job)


def games(jobs):
    rows = data.read(parent.OUT / "inputs.json")["matrix"]
    assert len(rows) == 256
    fit = data.read(OUT / "training.json")
    assert fit["checkpoint_sha256"] == league.v1.filehash(critic.CHECKPOINT)
    files = [OUT / "training.json", OUT / "lock.json", critic.CHECKPOINT, parent.OUT / "recount.json"]
    league.write_locked(OUT / "games-lock.json", study.h.j.manifest(files))
    sample = [next(r for r in rows if r["seed"] == seed and r["op"] == op)
              for seed in data.SEEDS for op in league.OPPONENTS]
    pool = study.s.old.exp.pool
    pool(game, [(r, PARITY) for r in sample if not path(r, PARITY).exists()], min(20, jobs))
    for row in sample:
        new, old = [data.read(path(row, a)) for a in (PARITY, LINEAR)]
        assert all(new[k] == old[k] for k in (*row, "score", "lineup", "opp_lineup", "digest", "audit"))
    print("matched 20 archived linear-policy action transcripts", flush=True)
    pending = [(row, arm) for row in rows for arm in (DIRECT, POLICY) if not path(row, arm).exists()]
    order = np.random.default_rng(357219).permutation(len(pending))
    pool(game, [pending[i] for i in order], jobs)


def report():
    for receipt in ("games-lock.json", "lock.json"):
        files = data.read(OUT / receipt)
        assert all(league.v1.filehash(data.ROOT / k) == v for k, v in files.items())
    rows = []
    weights = data.read(league.OUT / "weights.json")["weights"]
    manifest = data.read(parent.OUT / "inputs.json")
    for fixture in manifest["matrix"]:
        records = [data.read(path(fixture, a)) for a in ARMS]
        assert all(all(g[k] == v for k, v in fixture.items()) and
                   all(g[k] == records[0][k] for k in ("lineup", "opp_lineup")) for g in records)
        rows.append(dict(**fixture, lineup=records[0]["lineup"], opp_lineup=records[0]["opp_lineup"],
                         scores=[g["score"] for g in records], digests=[g["digest"] for g in records],
                         audits=[g["audit"] for g in records]))
    assert len({(r["index"], r["direction"]) for r in rows}) == len(rows) == 256
    stats = critic.full.primary.ev.statistics(rows, ARMS, weights)
    reference = data.read(parent.OUT / "recount.json")["scores"]
    for a in ARMS[:2]:
        np.testing.assert_allclose(stats["scores"][a], reference[a], rtol=0, atol=1e-12)
    league.write_locked(OUT / "evaluation.json", stats)
    display = critic.full.primary.ev.display
    t = data.read(OUT / "training.json")
    text = ["# A neural critic to rank eight joint moves", "",
            f"The four frozen PPO checkpoints feed the same search and independent shortlist proposer. The direct critic and reward-trained policy shared the original {t['boards']} disagreements, {t['menus']} distinct eligible menus and 10,761 terminal action outcomes. The critic estimates win-equivalent return from taking one candidate and playing the archived continuation. The separate policy learns from roster-excluded critic predictions with a KL penalty toward the search prior.", "",
            "| Player | W–D–L | Weighted score | Difference vs ordinary search [95%] | Difference vs linear chooser [95%] |",
            "|---|---:|---:|---:|---:|"]
    for j, arm in enumerate(ARMS):
        values = np.asarray([r["scores"][j] for r in rows])
        w, d, l = (int(np.sum(values == x)) for x in (1, .5, 0))
        assert w + d + l == 256
        rate = sum(mass * np.mean([r["scores"][j] for r in rows if r["op"] == op]) for op, mass in weights.items())
        np.testing.assert_allclose(rate, stats["scores"][arm], rtol=0, atol=1e-12)
        effects = [display(stats["paired"][arm + "/" + b]) if j > ARMS.index(b) else "—" for b in ARMS[:2]]
        text.append(f"| {TITLES[arm]} | {w}–{d}–{l} | {rate:.2%} | {effects[0]} | {effects[1]} |")
    text += ["", "| Paired change | Points [95%] | Loss to win or improved | Win to loss or worsened |", "|---|---:|---:|---:|"]
    for arm, other in ((DIRECT, LINEAR), (POLICY, LINEAR), (POLICY, DIRECT), (DIRECT, BASE), (POLICY, BASE)):
        e = stats["paired"][arm + "/" + other]
        text.append(f"| {TITLES[arm]} vs {TITLES[other]} | {display(e)} | {e['improved']} | {e['worsened']} |")
    text += ["", "| Opponent | Games | Weight | Ordinary | Linear | Neural critic | Critic-reward policy |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for op, mass in weights.items():
        subset = [r["scores"] for r in rows if r["op"] == op]
        scores = " | ".join(f"{v:.2%}" for v in np.mean(subset, axis=0))
        text.append(f"| {op} | {len(subset)} | {mass:.2%} | {scores} |")
    text += ["", "## Architecture and decisions", "",
             f"Each ensemble member encodes 112 public board features into 16 units and 41 per-move features into 24. Its shared 32-unit scoring layer sees the move embedding, board embedding, and mean of the eight move embeddings. The {t['critic_parameters']:,}-parameter critic uses the searched value gap as a residual prior, adds a board intercept and outputs a probability. The {t['policy_parameters']:,}-parameter policy outputs a categorical distribution over the eight moves. Both use the point fit and 16 board bootstrap fits. A change must beat the incumbent by one point after subtracting one bootstrap standard deviation.", "",
             f"The critic's roster-excluded RMSE for within-menu action differences was {t['held_centered_rmse']:.4f}. A predictor giving all eight moves the same score had RMSE {t['state_only_centered_rmse']:.4f}. The target was the observed three-draw mean after centering each menu. The actor maximized exact expected critic advantage minus 0.05 times KL to a fixed search prior, using eight roster-excluded folds for its critic reward. Terminal outcomes supervised the critic. This was an offline policy update.", "",
             "| Player | Changed final moves | Eligible decisions |", "|---|---:|---:|"]
    for j, a in enumerate(ARMS[1:], start=1):
        audits = [r["audits"][j] for r in rows]
        text.append(f"| {TITLES[a]} | {sum(x['changed_move'] for x in audits)} | {sum(x['fitted_chooser'] for x in audits)} |")
    text += ["", "The 256 games begin at native BC preview on 128 reciprocal roster pairs across model seeds 2–5. Both lineups, seats, opposing policies and battle seeds match the older development panel. Intervals resample matched pairs within opponent and panel. The linear control reproduced all 20 replay transcripts in the parity sample.", "",
             "[Protocol](protocol.md) · [Exact team assignments and submitted fours](../sketch5-mb-first-disagreement/teams.md) · [All training positions and evaluation fixtures](../sketch5-mb-full-menu-374/inputs.json) · [Fold membership](training.json) · [Fitted networks](models.pt) · [Individual outcomes](evaluation.json)"]
    (OUT / "README.md").write_text("\n".join(text) + "\n")
    print("\n".join(text[:10]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("games", "report"))
    p.add_argument("--jobs", type=int, default=48)
    args = p.parse_args()
    data.init()
    if args.stage == "games":
        games(args.jobs)
    else:
        report()

