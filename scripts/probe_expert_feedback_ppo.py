"""Count matched changes to the greedy action on the reserved probe trajectories."""

import json

import torch
from mb_expert_feedback_ppo import ARMS, OUT, PROBE, TRAIN, actor, data_file, joint
from mb_policy_iteration_eval import SEEDS


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    counts = dict(
        decisions=0,
        changed=0,
        labelled=0,
        changed_labelled=0,
        towards_planner=0,
        away_from_planner=0,
    )
    for seed in SEEDS:
        ppo, feedback = (actor(seed, arm) for arm in ARMS[1:])
        for game in range(TRAIN, TRAIN + PROBE):
            record = torch.load(data_file(seed, game), weights_only=False)
            for frame, label in zip(record["frames"], record["labels"], strict=True):
                picks = [
                    int(joint(model, [frame], temperature=1.0)[0].probs[0].argmax())
                    for model in (ppo, feedback)
                ]
                changed = picks[0] != picks[1]
                counts["decisions"] += 1
                counts["changed"] += changed
                if label is not None:
                    teacher = label[0][int(label[1].argmax())]
                    counts["labelled"] += 1
                    counts["changed_labelled"] += changed
                    counts["towards_planner"] += changed and picks[1] == teacher
                    counts["away_from_planner"] += changed and picks[0] == teacher
    path = OUT / "probe-action-changes.json"
    path.write_text(json.dumps(counts, indent=2) + "\n")
    print(path.read_text())


if __name__ == "__main__":
    main()
