"""Play fixed-budget full games with two learned opponent-response models."""
import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import eval_mb_joint_iql as evaluation
import mb_reply_return_gate as gate
import train_mb_contextual_replies as train

data = train.data
league = data.league
CONTEXT = evaluation.label("context")


def version(arm, seed):
    refs = [Path(__file__), Path(data.__file__), Path(train.__file__),
            Path(data.context.__file__), data.context.checkpoint(seed),
            data.context.ei.round_dir(2) / f"policy-{seed}.pt",
            data.helper(), data.ROOT / "simulator/league_reply_features.cjs",
            data.ROOT / "simulator/league_reply_engine.cjs",
            data.OUT / "protocol.md", data.OUT / "collection-inputs-v2.json",
            data.OUT / "supervised-inputs.json", train.checkpoint(seed),
            league.OUT / "weights.json", league.OUT / "protocol.json"]
    if arm == "returngatedreply":
        refs.extend([Path(gate.__file__), gate.gate_file(seed), gate.GATE / "inputs.json"])
    dest = data.OUT / "versions" / f"{arm}-{seed}.json"
    hashes = {str(p.relative_to(data.ROOT)): league.v1.filehash(p) for p in refs}
    league.write_locked(dest, dict(arm=arm, seed=seed, files=hashes))
    return dest


def play(job):
    arm, task = job

    def policy(mode, seed, own, foe, role, checkpoint=None):
        if role != "candidate" or arm == "parent":
            return data.context.ORIGINAL(mode, seed, own, foe, role, checkpoint)
        if arm == "learnedreply":
            return data.policy(seed, own, foe, gate.fitted(seed))
        if arm == "returngatedreply":
            return gate.gated_policy(seed, own, foe)
        raise ValueError(arm)

    with patch.object(league, "battle_policy", policy):
        league.play(task)


def run(arm, panel, jobs):
    template = None
    if arm != "parent":
        for seed in data.SEEDS:
            version(arm, seed)
        template = str(data.OUT / "versions" / (arm + "-{seed}.json"))
    args = SimpleNamespace(mode="heuristic", label=evaluation.PARENT if arm == "parent" else evaluation.label(arm),
                           checkpoint=template, seeds=data.SEEDS, panel=panel)
    label, tasks = league.prepare(args)
    def pending(t):
        _, _, seed, shift, pair, direction, op, *_ = t
        return not (league.RUN / "games" / label / f"{seed}-{shift}-{pair}-{direction}-{op}.json").exists()
    tasks = [t for t in tasks if pending(t)]
    tasks.sort(key=lambda t: (-league.OPPONENTS.index(t[6]), t[4], t[2], t[5]))
    if tasks:
        with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn"), initializer=data.init) as pool:
            for i, _ in enumerate(pool.map(play, [(arm, t) for t in tasks]), 1):
                if i % 64 == 0 or i == len(tasks):
                    print(label, i, "/", len(tasks), flush=True)


def main(arm, jobs):
    data.init()
    run(arm, "screen", jobs)
    result = evaluation.verify(arm, "screen", 640)
    result["against_context"] = evaluation.compare(CONTEXT, evaluation.label(arm), "screen", list(data.SEEDS))
    confirmation = None
    if result["weighted_score"] >= .70:
        run(arm, "full", jobs)
        run("parent", "full", jobs)
        with patch.dict(league.PANELS, {"confirmation": (5, 9)}):
            confirmation = evaluation.verify(arm, "confirmation", 1280)
    league.v1.save(data.OUT / f"verified-{arm}.json", dict(screen=result, independent_confirmation=confirmation))
    print(arm, result["weighted_score"], result["against_context"]["paired_95_ci"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=train.ARMS)
    parser.add_argument("--jobs", type=int, default=22)
    args = parser.parse_args()
    main(args.arm, args.jobs)

