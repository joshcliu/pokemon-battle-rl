"""Verify disagreement labels and export replayable decisions from the training and probe games."""

import csv
import gzip
import json
from collections import Counter
from pathlib import Path

import torch
from mb_disagreement_ppo import OUT, PROBE, SEEDS, TRAIN, game_path, roster_lock
from mb_policy_iteration_eval import SPEC


def audit():
    fresh = set(roster_lock()["sha256"])
    trained = set(SPEC["own_train"] + SPEC["foe_train"])
    stats = {"train": Counter(), "probe": Counter()}
    sims = set()
    file = OUT / "positions.csv.gz"
    with gzip.open(file.with_suffix(".tmp"), "wt", newline="") as h:
        w = csv.writer(h)
        w.writerow(
            (
                "split",
                "seed",
                "game",
                "sim",
                "own",
                "foe",
                "side",
                "step",
                "turn",
                "worlds",
                "parent_move",
                "planner_move",
                "sampled_move",
                "disagreement",
            )
        )
        for seed in SEEDS:
            for game in range(TRAIN + PROBE):
                d = torch.load(game_path(seed, game), weights_only=False)
                assert (d["seed"], d["game"]) == (seed, game) and d["sim"] not in sims
                sims.add(d["sim"])
                assert {d["own"], d["foe"]} <= trained and not {d["own"], d["foe"]} & fresh
                split = "train" if game < TRAIN else "probe"
                tally = stats[split]
                tally["games"] += 1
                for step, (frm, dec, actual, label) in enumerate(
                    zip(d["frames"], d["decisions"], d["actions"], d["labels"], strict=True)
                ):
                    turn, parent, planner, worlds = dec
                    diff = planner is not None and parent != planner
                    assert (label is not None) == diff
                    if diff:
                        assert label[0] == [planner] and label[1].tolist() == [1.0]
                    tally["decisions"] += 1
                    tally["searched"] += planner is not None
                    tally["disagreements"] += diff
                    if planner is None:
                        continue
                    assert worlds >= 2
                    pairs = frm[1].tolist()
                    w.writerow(
                        (
                            split,
                            seed,
                            game,
                            d["sim"],
                            Path(d["own"]).stem,
                            Path(d["foe"]).stem,
                            d["side"],
                            step,
                            turn,
                            worlds,
                            str(pairs[parent]),
                            str(pairs[planner]),
                            str(pairs[actual]),
                            int(diff),
                        )
                    )
    file.with_suffix(".tmp").replace(file)
    (OUT / "collection.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    audit()
