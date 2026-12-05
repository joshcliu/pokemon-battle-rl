"""Train on the planner's executed return and compare with averaging the proposed commands' returns."""
import argparse
from functools import lru_cache
from itertools import combinations

import numpy as np
import torch

import mb_search_aware_proposals as study

original = study.original
fit = original.fit
data, league = study.data, study.league
SIMPLE, EXECUTED = "pairmeanproposer", "executedreturnproposer"
SUBSETS = torch.tensor(study.SUBSETS, dtype=torch.long)


def checkpoint(arm, seed):
    return study.RUN / "models" / f"{arm}-{seed}.pt"


@lru_cache(maxsize=8)
def trained(arm, seed):
    ck = torch.load(checkpoint(arm, seed), weights_only=True, map_location="cpu")
    assert (ck["arm"], ck["seed"]) == (arm, seed)
    model = fit.actor.load(seed, fit.TARGET, fit.actor.UPDATES)
    model.load_state_dict(ck["model"])
    return model.eval().requires_grad_(False)


def bank(seed):
    traces = {row["index"]: row for row in data.read(study.OUT / "returns.json")["rows"]}
    rows = []
    for board in fit.bank(seed):
        row = traces[board["index"]]
        outcomes = board["outcomes"][:, SUBSETS.numpy()].mean(axis=-1)
        rows.append(dict(**board, executed=np.asarray(row["executed"]), mean=outcomes, winners=row["actions"]))
    return rows


def logits(model, frames):
    raw = model(frames)[0]
    return raw[:, SUBSETS].sum(dim=-1) / study.study.TEMP


def train(job):
    arm, seed = job
    rows = [row for row in bank(seed) if not row["validation"]]
    frames = [row["frame"] for row in rows]
    objective = "executed" if arm == EXECUTED else "mean"
    returns = torch.tensor(np.stack([row[objective][:4].mean(axis=0) for row in rows]), dtype=torch.float32)
    ids = torch.arange(len(rows))
    model = fit.actor.load(seed, fit.TARGET, fit.actor.UPDATES).eval()
    generator = torch.Generator().manual_seed(830144 + seed)
    weights = fit.weights(rows, seed)
    opt = torch.optim.AdamW([{"params": model.encoder.pokemon_encoder.layers[-1].parameters(), "lr": 3e-5},
                             {"params": model.head.parameters(), "lr": 2e-4}], eps=1e-5, weight_decay=.001)
    def predict(batch):
        return logits(model, [frames[int(k)] for k in batch])
    with torch.no_grad():
        old = torch.cat([predict(chunk).log_softmax(1) for chunk in ids.split(24)])
        collected_by_seed = torch.tensor([r["seed"] == seed for r in rows])
        assert (old[collected_by_seed].argmax(1) == 0).all()
    prob = old.exp()
    advantages = returns - (prob * returns).sum(1, keepdim=True)
    advantages /= advantages.square().mean().sqrt().clamp_min(.03)
    curves = []
    for epoch in range(fit.EPOCHS):
        for ix in ids[torch.randperm(len(rows), generator=generator)].split(16):
            lp = predict(ix).log_softmax(1)
            ratio = (lp-old[ix]).exp()
            objective_gain = torch.minimum(ratio*advantages[ix], ratio.clamp(.8,1.2)*advantages[ix])
            kl = (prob[ix]*(old[ix]-lp)).sum(1)
            loss = (weights[ix] * (-(prob[ix]*objective_gain).sum(1) + .10*kl)).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            current = torch.cat([predict(k).log_softmax(1) for k in ids.split(24)])
            curves.append(dict(epoch=epoch+1, changed=int((old.argmax(1)!=current.argmax(1)).sum()),
                               kl=float((weights*(prob*(old-current)).sum(1)).mean()),
                               expected_gain=float((weights*((current.exp()-prob)*returns).sum(1)).mean())))
    path = checkpoint(arm, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(dict(arm=arm, seed=seed, model=model.state_dict()), tmp)
    tmp.replace(path)
    league.write_locked(study.OUT / f"{arm}-{seed}.json", dict(curves=curves, sha256=league.v1.filehash(path)))


@torch.no_grad()
def summarize():
    keys = ("reachable", "distinct", "split_gain", "mean_gain", "executed_gain", "executed_vs_mean",
            "changed_pair", "changed_move")
    weights = data.read(league.OUT / "weights.json")["weights"]
    rows = []
    splits = [(list(a), sorted(set(range(6))-set(a))) for a in combinations(range(6), 3)]
    for seed in data.SEEDS:
        for r in bank(seed):
            if r["seed"] != seed:
                continue
            y = r["executed"]
            validation = r["validation"]
            scored = y if validation else y[4:]
            means = scored.mean(0)
            picks = [int(logits(trained(arm, seed), [r["frame"]]).argmax(1)) for arm in (SIMPLE, EXECUTED)]
            simple, aware = picks
            choices = len(set(map(tuple, r["winners"])))
            check = np.mean([(y[b, int(y[a].mean(0).argmax())]-y[b, 0]).mean() for a,b in splits])
            rows.append(dict(index=r["index"], op=r["op"], validation=validation, picks=picks, possible=choices,
                values=[float(choices>1), choices, check, means[simple]-means[0], means[aware]-means[0],
                        means[aware]-means[simple], float(aware!=0), float(r["winners"][aware]!=r["winners"][0])]))
    stats = {}
    for held, label in ((False, "unused_fitting"), (True, "held")):
        group = [r for r in rows if r["validation"] == held]
        point = np.zeros(len(keys))
        boot = np.zeros((24000, len(keys)))
        rng = np.random.default_rng(712542)
        for op, weight in weights.items():
            x = np.array([r["values"] for r in group if r["op"] == op])
            point += weight*x.mean(0)
            boot += weight*x[rng.integers(len(x), size=(len(boot), len(x)))].mean(1)
        metrics = {k: dict(mean=float(point[j]), interval=np.quantile(boot[:,j], [.025,.975]).tolist()) for j,k in enumerate(keys)}
        stats[label] = dict(boards=len(group), variable=sum(r["possible"]>1 for r in group), metrics=metrics)
    held = {k: v["mean"] for k,v in stats["held"]["metrics"].items()}
    passed = held["split_gain"] >= .01 and min(held["executed_gain"],held["executed_vs_mean"]) >= .005 and stats["unused_fitting"]["metrics"]["executed_gain"]["mean"] > 0
    league.write_locked(study.OUT / "branches.json", dict(stats=stats, passed=passed, fixtures=rows))
    print("held", stats["held"], "full-game gate", passed, flush=True)


def main(jobs):
    files = [study.OUT / "inputs.json", study.OUT / "returns.json", study.OUT / "traces.json", study.study.OUT / "returns.json"]
    from pathlib import Path
    files.append(Path(__file__))
    league.write_locked(study.OUT / "fit-lock.json", {str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files})
    study.study.exp.pool(train, [(a,s) for s in data.SEEDS for a in (SIMPLE,EXECUTED) if not (study.OUT / f"{a}-{s}.json").exists()], jobs)
    summarize()


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    args=parser.parse_args()
    data.init()
    main(args.jobs)

