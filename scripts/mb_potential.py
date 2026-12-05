"""Freeze a public-state win estimate before starting the three matched PPO arms."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from mb_disagreement_ppo import game_path
from mb_policy_iteration_eval import SEEDS, SPEC
from mb_roster_ppo import batch
from mb_residual_preview import save
from vgc_posttrain import ROOT, players

RUN = ROOT / "runs/sketch5-mb-potential-ppo"
OUT = ROOT / "results/sketch5-mb-potential-ppo"
ARMS = ("terminal", "shaped", "critic")
STEPS = (16384, 65536, 262144)


def json_file(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


@torch.no_grad()
def embed(raw):
    base = players()[0].policy
    obs = batch(raw)
    x = base.mlp_extractor.forward_critic(base.vf_features_extractor(obs))
    return x


@lru_cache(maxsize=1)
def params():
    return torch.load(RUN / "potential.pt", weights_only=True, map_location="cpu")


@torch.no_grad()
def potential(raw):
    p = params()
    return 2 * torch.sigmoid(embed(raw) @ p["coef"] + p["bias"]) - 1


def dataset(games, seen):
    rows, labels, weights = [], [], []
    for seed in SEEDS:
        for idx in games:
            g = torch.load(game_path(seed, idx), map_location="cpu", weights_only=False)
            assert g["seed"] == seed and g["game"] == idx and g["sim"] not in seen
            seen.add(g["sim"])
            assert {g["own"], g["foe"]} <= set(SPEC["own_train"] + SPEC["foe_train"])
            frames = [f[0] for f in g["frames"]]
            n = len(frames)
            rows.append(embed(frames).numpy())
            labels.extend([(g["reward"] + 1) / 2] * n)
            weights.extend([1 / n] * n)
    return np.concatenate(rows).astype("float64"), np.array(labels), np.array(weights)


def expit(x):
    return np.exp(-np.logaddexp(0., -x))


def fit():
    seen = set()
    x, y, weight = dataset(range(256), seen)
    assert len(seen) == 1024
    v, target, vw = dataset(range(256, 288), seen)
    assert len(seen) == 1152
    weight /= weight.sum()
    vw /= vw.sum()
    mean = weight @ x
    sd = np.sqrt(weight @ ((x - mean) ** 2)).clip(1e-4)
    z = (x - mean) / sd
    def objective(theta):
        score = z @ theta[:-1] + theta[-1]
        r = weight * (expit(score) - y)
        loss = weight @ (np.logaddexp(0, score) - y * score) + .005 * (theta[:-1] @ theta[:-1])
        return loss, np.r_[z.T @ r + .01 * theta[:-1], r.sum()]
    design = np.column_stack((z, np.ones(len(z))))
    theta = np.zeros(design.shape[1])
    penalty = np.diag(np.r_[np.full(z.shape[1], .01), 0.])
    for _ in range(60):
        loss, grad = objective(theta)
        if np.max(np.abs(grad)) < 1e-8:
            break
        probability = expit(design @ theta)
        hessian = design.T @ ((weight*probability*(1-probability))[:,None]*design) + penalty
        direction = np.linalg.solve(hessian, grad)
        step = 1.
        while objective(theta-step*direction)[0] > loss and step>1e-8:
            step *= .5
        theta -= step*direction
    assert np.max(np.abs(objective(theta)[1])) < 1e-7
    coef = theta[:-1] / sd
    bias = float(theta[-1] - mean @ coef)
    prob = expit(v @ coef + bias)
    prev = float(weight @ y)
    def metrics(p):
        return dict(brier=float(vw @ ((p-target)**2)),
                    log_loss=float(-vw @ (target*np.log(p) + (1-target)*np.log1p(-p))))
    bins = []
    for i in range(5):
        mask = np.minimum(4, (prob * 5).astype(int)) == i
        if mask.any():
            bins.append(dict(bin=i, prefixes=int(mask.sum()), mean_prediction=float(np.average(prob[mask],weights=vw[mask])),
                             observed_score=float(np.average(target[mask],weights=vw[mask]))))
    result = dict(train_games=1024, validation_games=128, train_prefixes=len(x), validation_prefixes=len(v),
                  training_prevalence=prev, validation_observed=float(vw @ target), validation_predicted=float(vw @ prob),
                  frozen=metrics(prob), constant=metrics(np.full_like(target, prev)), bins=bins)
    # Save only after reproducing the fitted logits using inference precision.
    ck = dict(coef=torch.tensor(coef,dtype=torch.float32), bias=torch.tensor(bias,dtype=torch.float32))
    np.testing.assert_allclose(torch.sigmoid(torch.tensor(v,dtype=torch.float32) @ ck["coef"] + ck["bias"]).numpy(), prob, atol=1e-5)
    save(RUN / "potential.pt", ck)
    json_file(OUT / "calibration.json",result)
    print(json.dumps(result),flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    fit()
