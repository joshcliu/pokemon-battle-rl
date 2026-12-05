"""Use the linear intervention gate and the neural critic's replacement ranking."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import eval_mb_neural_move_critic as ev

ARM = "linear-gate-neural-order"
OUT, RUN = ev.OUT, ev.RUN


def policy(seed, arm, own, foe, audit):
    assert arm == ARM
    proposer, linear = ev.linear_parameters()
    networks = ev.critic.networks(ev.DIRECT)
    player = ev.study.Player(seed, own, foe, audit)

    def act(match, view, raw):
        def route(x):
            return ev.critic.full.proposer_pick(dict(alternate=True, x=x), proposer)
        rec, menu = ev.critic.full.search(player, seed, match, view, raw, route)
        linear_pick = ev.critic.full.chooser_pick(menu, linear)
        chosen = 0
        if linear_pick:
            inputs = [torch.as_tensor(v, dtype=torch.float32).unsqueeze(0)
                      for v in (rec["proposal"], menu["x"], menu["gap"])]
            estimates = torch.cat([model(*inputs).sigmoid() for model in networks])
            margins = estimates - estimates[:, :1]
            scores = margins[0] - margins[1:].std(0)
            chosen = 1 + int(scores[1:].argmax())
        for name, count in (("eligible", menu["safe"]), ("changed", chosen != 0),
                            ("different_replacement", chosen != linear_pick)):
            key = "neural_replacement_" + name
            audit[key] = audit.get(key, 0) + int(count)
        return menu["actions"][chosen]
    return act


def game(job):
    runner = ev.study.s.old.exp.games
    with patch.object(runner, "RUN", RUN), patch.object(runner, "policy", policy):
        runner.game(job)


def main(jobs=64):
    inputs = [Path(__file__), OUT / "gate-protocol.md", OUT / "games-lock.json",
              OUT / "evaluation.json", ev.critic.CHECKPOINT]
    ev.league.write_locked(OUT / "gate-lock.json", ev.study.h.j.manifest(inputs))
    fixtures = ev.data.read(ev.parent.OUT / "inputs.json")["matrix"]
    tasks = [(r, ARM) for r in fixtures if not ev.path(r, ARM).exists()]
    ev.study.s.old.exp.pool(game, tasks, jobs)
    arms = (ev.BASE, ev.LINEAR, ev.DIRECT, ARM)
    rows = []
    counts = dict(changed=0, eligible=0, different_replacement=0)
    for fixture in fixtures:
        g = [ev.data.read(ev.path(fixture, a)) for a in arms]
        assert all(all(x[k] == v for k, v in fixture.items()) and
                   all(x[k] == g[0][k] for k in ("lineup", "opp_lineup")) for x in g)
        original = RUN / "initial-gate-audit" / ARM / ev.path(fixture, ARM).name
        if original.exists():
            reference = ev.data.read(original)
            assert all(reference[k] == g[-1][k] for k in (*fixture, "score", "digest", "lineup", "opp_lineup", "turns"))
        for k in counts:
            counts[k] += g[-1]["audit"]["neural_replacement_" + k]
        rows.append(dict(**fixture, scores=[x["score"] for x in g], digests=[x["digest"] for x in g]))
    stats = ev.critic.full.primary.ev.statistics(rows, arms, ev.data.read(ev.league.OUT / "weights.json")["weights"])
    archived = ev.data.read(OUT / "evaluation.json")["scores"]
    for a in arms[:-1]:
        np.testing.assert_allclose(stats["scores"][a], archived[a], rtol=0, atol=1e-12)
    ev.league.write_locked(OUT / "gate.json", dict(**stats, counts=counts))
    wins, draws, losses = [sum(r["scores"][-1] == v for r in rows) for v in (1, .5, 0)]
    assert wins + draws + losses == 256
    text = ["# How much of the loss comes from overriding search too often?", "",
            f"With the linear intervention rule and neural replacement ranking the player went {wins}–{draws}–{losses} for {stats['scores'][ARM]:.2%} weighted. It changed {counts['changed']} of {counts['eligible']} eligible decisions. It picked a different replacement than the linear chooser on {counts['different_replacement']} of those changes.", "",
            "| Matched reference | Weighted change, points [95%] | Improved | Worsened |",
            "|---|---:|---:|---:|"]
    for a in arms[:-1]:
        d = stats["paired"][ARM + "/" + a]
        text.append(f"| {ev.TITLES[a]} | {ev.critic.full.primary.ev.display(d)} | {d['improved']} | {d['worsened']} |")
    text += ["", "The intervention rule is identical on a given board. A different replacement can change which boards the players visit next. This exploratory comparison reuses the primary development panel.", "",
             "[Primary comparison](README.md) · [Follow-up protocol](gate-protocol.md) · [Paired outcomes](gate.json)"]
    (OUT / "gate.md").write_text("\n".join(text) + "\n")
    print("\n".join(text[:9]), flush=True)


if __name__ == "__main__":
    ev.data.init()
    main()

