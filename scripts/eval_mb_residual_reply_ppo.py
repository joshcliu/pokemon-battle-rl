"""Evaluate learned legal reply corrections from preview on the locked reciprocal schedule."""
import argparse
import functools
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import eval_mb_belief_action_ppo as primary
import mb_residual_reply_data as study
import train_mb_residual_reply as train

net, exp, play, data, league, inc = study.net, study.exp, study.play, study.data, study.league, study.inc
CONTROL = ("incumbent", exp.ARMS[-1])
ARMS = (*CONTROL, *study.ARMS)


@functools.lru_cache(maxsize=4)
def fitted(seed):
    model = train.Residual(seed)
    saved = torch.load(train.checkpoint(seed), weights_only=True, map_location="cpu")
    assert saved["seed"] == seed
    model.load_state_dict(saved["model"])
    return model.eval().requires_grad_(False)


def policy(seed, arm, own, foe, audit):
    assert arm in (*study.ARMS, "identity")
    with patch.object(inc, "backend", lambda _: study.service()):
        if arm == study.ARMS[-1]:
            choose = play.policy(seed, exp.ARMS[-1], exp.UPDATES, own, foe)
        else:
            choose = inc.policy(seed, own, foe, "modalreply")

    @torch.no_grad()
    def act(match, view, raw):
        info, sheet = exp.information(match)
        previous = exp.actor.ei.public_beliefs

        def beliefs(*args, **kwargs):
            original = previous(*args, **kwargs)
            if arm == "identity":
                shift = [0.] * (exp.CLASSES ** 2)
            else:
                board = net.boards(seed, [raw["observation"][0].numpy()], [info])[0]
                estimate, _ = fitted(seed)(net.batch([board], False))
                shift = estimate[0].flatten().tolist()
            payload = dict(sheet=sheet, shift=shift, audit=False)
            return [dict(b, replyResidual=payload) for b in original]

        with patch.object(exp.actor.ei, "public_beliefs", beliefs):
            return choose(match, view, raw)
    return act


def path(r, a):
    folder = exp.RUN if a in CONTROL else study.RUN
    return folder / "games" / a / f"{r['index']}-{r['direction']}.json"


@torch.no_grad()
def game(task):
    with patch.object(exp.games, "RUN", study.RUN), patch.object(exp.games, "policy", policy):
        exp.games.game(task)


def parity(jobs):
    rows = data.read(exp.OUT / "parity.json")["fixtures"]
    schedules = [{k: v for k, v in r.items() if k not in ("lineup", "opp_lineup", "digest", "reward")} for r in rows]
    exp.pool(game, [(r, "identity") for r in schedules], jobs)
    for r in rows:
        output = data.read(path(r, "identity"))
        assert output["digest"] == r["digest"] and output["score"] == (1 + r["reward"]) / 2
        assert all(output[k] == r[k] for k in ("lineup", "opp_lineup", "sim", "seat"))
    league.write_locked(study.OUT / "parity.json", dict(games=len(rows), fixtures=rows))


def select(jobs):
    decision = data.read(study.OUT / "decision.json")
    if not decision["advance"]:
        league.write_locked(study.OUT / "selection.json", dict(selected=None, forecast_gate=False, fixtures=[]))
        return
    refs = [Path(__file__), Path(train.__file__), study.OUT / "decision.json", study.OUT / "inputs.json",
            exp.OUT / "checkpoint-lock.json", data.ROOT / "simulator/belief_reply_residual.cjs"]
    league.write_locked(study.OUT / "checkpoint-lock.json",
                        {str(p.relative_to(data.ROOT)): league.v1.filehash(p) for p in refs})
    matrix = data.read(study.OUT / "inputs.json")["matrix"]
    source = data.read(exp.OUT / "selection.json")["fixtures"]
    by_pair = {(r["index"], r["direction"]): r for r in source}
    tasks = [(r, a) for r in matrix for a in study.ARMS if not path(r, a).exists()]
    rng = np.random.default_rng(9821515)
    exp.pool(game, [tasks[i] for i in rng.permutation(len(tasks))], jobs)
    rows = []
    for r in matrix:
        records = [data.read(path(r, a)) for a in ARMS]
        reference = by_pair[r["index"], r["direction"]]
        for rec in records:
            assert all(rec[k] == reference[k] for k in (*r, "lineup", "opp_lineup"))
        for idx, arm in enumerate(CONTROL):
            original = primary.ARMS.index(arm)
            assert records[idx]["digest"] == reference["digests"][original]
            assert records[idx]["score"] == reference["scores"][original]
        rows.append(dict(**r, lineup=reference["lineup"], opp_lineup=reference["opp_lineup"],
                         scores=[x["score"] for x in records], digests=[x["digest"] for x in records]))
    avg = np.zeros(len(ARMS))
    boot = np.zeros((24000, len(ARMS)))
    by_opponent = {}
    by_seed = {s: np.zeros(len(ARMS)) for s in data.SEEDS}
    for op, weight in data.read(league.OUT / "weights.json")["weights"].items():
        cells = [r for r in rows if r["op"] == op]
        indexes = sorted({r["index"] for r in cells})
        pairs = np.array([np.mean([r["scores"] for r in cells if r["index"] == i], axis=0) for i in indexes])
        avg += weight * pairs.mean(0)
        boot += weight * pairs[rng.integers(len(pairs), size=(len(boot), len(pairs)))].mean(1)
        by_opponent[op] = pairs.mean(0).tolist()
        for seed in by_seed:
            by_seed[seed] += weight * np.mean([r["scores"] for r in cells if r["seed"] == seed], 0)
    np.testing.assert_allclose(np.mean(list(by_seed.values()), 0), avg)
    best = 2 + int(avg[2:].argmax())
    comparisons = {ARMS[i]: primary.contrast(boot, avg, i, 0) for i in (1, 2, 3)}
    comparisons["corrected_vs_original_paired_ppo"] = primary.contrast(boot, avg, 3, 1)
    selected = ARMS[best] if avg[best] - avg[0] >= .01 else None
    league.write_locked(study.OUT / "selection.json", dict(selected=selected, forecast_gate=True, fixtures=rows,
                        order=ARMS, scores=dict(zip(ARMS, avg.tolist())), paired=comparisons, by_opponent=by_opponent,
                        by_seed={s: vals.tolist() for s, vals in by_seed.items()}))


def version(arm, seed):
    refs = [study.OUT / "checkpoint-lock.json", study.OUT / "selection.json", train.checkpoint(seed)]
    if arm == study.ARMS[-1]:
        refs.append(net.ckpt(seed, exp.ARMS[-1], exp.UPDATES))
    dest = study.OUT / "versions" / f"{arm}-{seed}.json"
    league.write_locked(dest, {str(p.relative_to(data.ROOT)): league.v1.filehash(p) for p in refs})
    return dest


def league_game(t):
    arm, task = t
    if arm == "parent":
        return inc.ev.play(t)
    def factory(mode, seed, own, foe, role, checkpoint=None):
        if role == "candidate":
            return policy(seed, arm, own, foe, {})
        return data.context.ORIGINAL(mode, seed, own, foe, role, checkpoint)
    with patch.object(league, "battle_policy", factory):
        league.play(task)


def report():
    stages = ("data", "training", "parity", "select", "screen")
    statuses = {s: int((study.RUN / (s + ".status")).read_text()) for s in stages}
    assert not any(statuses.values())
    fits = [data.read(study.OUT / f"fit-{s}.json") for s in data.SEEDS]
    held = fits[0]["positions"]
    for f in fits[1:]:
        assert [[r[k] for k in ("index","y","supported")] for r in held] == [[r[k] for k in ("index","y","supported")] for r in f["positions"]]
    metrics = data.read(study.OUT / "decision.json")
    selection = data.read(study.OUT / "selection.json")
    gate = data.read(study.OUT / "verified.json")
    lines = ["# Does a public transformer improve the opponent model already guiding search?", "",
        f"Each of four seeds used {fits[0]['train']:,} fitting positions. We tested on {len(held):,} separate public positions from 64 roster-disjoint fixtures. The sampled worlds gave the revealed action positive probability on {sum(r['supported'] for r in held)} positions. Likelihood uses those supported positions. Accuracy uses all {sum(min(r['y']) >= 0 for r in held)} positions with both commands visible. Both scores weight the five opponent types as in the league.", "",
        "| Public predictor | Negative log likelihood ↓ | Exact opposing move-and-target pair |", "|---|---:|---:|"]
    for name, loss, exact in zip(("Existing legal reply distribution", "Learned correction to legal replies",
                                   "Direct neural forecast"), metrics["loss"], metrics["exact"], strict=True):
        lines.append(f"| {name} | {loss:.3f} | {exact:.2%} |")
    lines += ["", "A zero correction reproduced the complete archived action transcript on all ten parity games."]
    if selection["forecast_gate"]:
        lines += ["", "| Policy | Weighted score, 128 full games | Gain vs incumbent, points [paired 95%] |",
                  "|---|---:|---:|"]
        for a, label in zip(ARMS, ("Incumbent", "Paired belief PPO", "Corrected replies", "Paired belief PPO with corrected replies"), strict=True):
            d = selection["paired"].get(a)
            effect = "Reference" if d is None else f"{100*d['delta']:+.2f} [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}]"
            lines.append(f"| {label} | {selection['scores'][a]:.2%} | {effect} |")
        lines += ["", "The four policies used identical tournament rosters, native BC lineups, opponents, seats and simulator seeds. Intervals resample reciprocal pairs within opponent."]
        if gate["screen"]:
            lines += ["", f"The promoted candidate scored {gate['screen']['weighted_score']:.2%} on the 640-game development league."]
        else:
            lines += ["", "The challenger fell short of the one-point promotion margin."]
        if gate["confirmation"]:
            lines += ["", f"The 1,280-game confirmation scored {gate['confirmation']['weighted_score']:.2%}."]
    else:
        lines += ["", "The learned correction missed the prespecified likelihood gate. Full-game evaluation stopped at that gate."]
    lines += ["", "[Protocol](protocol.md) · [Team matrices and seeds](inputs.json) · [Original games and selected fours](worlds.json) · [Four-seed forecast comparison](decision.json) · [Full-game outcomes](selection.json) · [League verification](verified.json)"]
    (study.OUT / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("parity", "select", "screen", "report", "drive"))
    p.add_argument("--jobs", type=int, default=24)
    args = p.parse_args()
    data.init()
    if args.stage == "drive":
        import drive_mb_natural_actor_recovery as runner
        for key in ("parity", "select", "screen", "report"):
            if key == "select" and data.read(study.OUT / "decision.json")["advance"]:
                status = exp.RUN / "select.status"
                while not status.exists():
                    if (exp.RUN / "evaluation.status").exists():
                        raise RuntimeError("Primary evaluator finished without the matched controls")
                    time.sleep(8)
                assert int(status.read_text()) == 0
            runner.stage(study.RUN, key, Path(__file__).name, key, "--jobs", args.jobs)
    elif args.stage == "parity":
        parity(args.jobs)
    elif args.stage == "select":
        select(args.jobs)
    elif args.stage == "screen":
        gate = exp.games.gate
        arm = data.read(study.OUT / "selection.json")["selected"]
        with patch.object(gate, "OUT", study.OUT), patch.object(gate, "ARM", arm), patch.object(gate, "play", league_game), patch.object(gate, "version", version):
            gate.screen(args.jobs)
    else:
        report()

