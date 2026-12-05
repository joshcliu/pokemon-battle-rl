"""Backpropagate game returns through a public reply forecast and an allied command critic."""
import argparse
import functools
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import mb_natural_payoffs as natural
import mb_partner_proposals as evaluation
import train_mb_joint_payoff as payoff

study, data, league = payoff.study, payoff.data, payoff.league
NAME = "sketch5-mb-joint-return-gradient"
RUN, OUT = data.ROOT / "runs" / NAME, data.ROOT / "results" / NAME
SCOPE = SimpleNamespace(RUN=RUN, OUT=OUT, cross=study.cross, pool=study.pool)
ARMS = ("detachedbelief", "jointreturnbelief")
TITLES = ("Detached terminal gradient", "Joint terminal gradient")
BOUND = .20
tensor = functools.partial(torch.as_tensor, dtype=torch.float64)


def observation(board, seed):
    z = payoff.design(board, seed)
    other = z[0].copy()
    other[:, -110:] = 0.
    value = np.concatenate([z, other[None]], axis=0)
    mass = np.maximum([*board["mass"], 1 - sum(board["mass"])], .04)
    mass /= sum(mass)
    reply = []
    for order in board["replies"]:
        parts = [payoff.move_features(t) for t in order.split(",")]
        moves = np.stack([f for f, _ in parts])
        targets = [t for _, t in parts]
        reply.append([1., 0., *moves.sum(0), float(len(targets) == 2 and targets[0] > 0 and targets[0] == targets[1])])
    reply.append([0., 1.] + [0.] * 11)
    reply = np.column_stack((reply, np.log(mass)))
    return value, np.asarray(reply), mass


def observed(board):
    orders = [study.signature(cmd) for cmd in board["replies"]]
    label = study.signature(board["actual"])
    return orders.index(label) if label in orders else 2


def prepare(rows, natural_bank, seed):
    groups = {}
    for r in rows:
        if not r["held"]:
            groups.setdefault(r["op"], {}).setdefault(r["index"], []).append(r)
    cases, weights = [], []
    for buckets in groups.values():
        for members in buckets.values():
            for r in members:
                cases.append(r)
                weights.append(1 / (len(groups) * len(buckets) * len(members)))
    w = tensor(weights)
    assert np.isclose(weights and sum(weights), 1.)
    obs = [observation(r["board"], seed) for r in cases]
    x, f, prior = [tensor(np.stack(col)) for col in zip(*obs, strict=True)]
    scale = torch.sqrt((w * x.square().mean((1, 2)).T).sum(1)).clamp_min(.04)
    gap = tensor([np.subtract(b["scores"], b["scores"][0]).tolist() for b in (r["board"] for r in cases)])
    forced = tensor(np.stack([r["y"].mean(0) for r in cases]))
    nat = tensor(np.stack([np.mean(natural_bank[f"{r['index']}-{r['key']}"], axis=0) for r in cases]))
    return (x / scale, f, prior, gap, forced-forced[:,:,:1], nat-nat[:,:1],
            torch.tensor([observed(r["board"]) for r in cases]), w, scale)


def fit_model(prepared, joint):
    x, f, prior, gap, forced, nat, labels, w, scale = prepared
    theta = torch.nn.Parameter(torch.zeros(x.shape[-1], dtype=x.dtype))
    phi = torch.nn.Parameter(torch.zeros(f.shape[-1], dtype=f.dtype))
    optimizer = torch.optim.Adam([theta, phi], lr=.006)
    for _ in range(120):
        optimizer.zero_grad()
        log_p = torch.log_softmax(prior.log() + 1.5 * torch.tanh(f @ phi), dim=1)
        p = log_p.exp()
        correction = BOUND * torch.tanh((x @ theta) / BOUND)
        cond = gap[:,None,:] + correction
        belief = p if joint else p.detach()
        game = (belief[:,:,None] * cond).sum(dim=1)
        natural_loss = (game[:,1:] - nat[:,1:]).square().mean(1)
        forced_loss = ((cond[:,:2,1:] - forced[:,:,1:]).square().mean(2) *
                       (prior[:,:2] / prior[:,:2].sum(1, keepdim=True))).sum(1)
        reply_loss = -log_p.gather(1, labels[:,None]).squeeze(1)
        kl = (p * (log_p - prior.log())).sum(1)
        loss = w @ (.65*natural_loss + .35*forced_loss + .04*reply_loss + .02*kl)
        loss = loss + .10*theta.square().sum() + .003*phi.square().sum()
        loss.backward()
        optimizer.step()
    return dict(critic=(theta.detach()/scale).tolist(), forecast=phi.detach().tolist())


def infer(board, seed, model):
    value, reply, prior = observation(board, seed)
    logits = np.log(prior) + 1.5*np.tanh(reply @ model["forecast"])
    p = np.exp(logits-logits.max())
    p /= p.sum()
    values = np.asarray(board["scores"]) - board["scores"][0]
    values = values + p @ (BOUND*np.tanh((value @ model["critic"]) / BOUND))
    k = int(np.flatnonzero(values >= values.max()-1e-8)[0])
    return k, p


def fit():
    torch.set_num_threads(1)
    refs = [Path(__file__), OUT/"protocol.md", natural.OUT/"natural.json", study.OUT/"matrix.json",
            study.OUT/"fit-inputs.json", Path(payoff.__file__)]
    league.write_locked(OUT/"fit-inputs.json", {str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in refs})
    bank = data.read(natural.OUT/"natural.json")["outcomes"]
    rows = payoff.records()
    held = [r for r in rows if r["held"]]
    models = {}
    for seed in data.SEEDS:
        inputs = prepare(rows, bank, seed)
        for arm in ARMS:
            models[arm,seed] = fit_model(inputs, arm==ARMS[1])
            league.write_locked(OUT/f"{arm}-{seed}.json", models[arm,seed])
    examples = []
    for r in held:
        b = r["board"]
        scored = [infer(b, r["seed"], models[a,r["seed"]]) for a in ARMS]
        returns = np.mean(bank[f"{r['index']}-{r['key']}"], axis=0)
        ks, ps = zip(*scored, strict=True)
        label = observed(b)
        loss = [-np.log(p[label]) for p in ps]
        brier = [np.square(p-np.eye(3)[label]).sum() for p in ps]
        v = [returns[ks[0]]-returns[0], returns[ks[1]]-returns[0], returns[ks[1]]-returns[ks[0]],
             *loss, *brier, .5*np.abs(ps[0]-ps[1]).sum(), float(ks[0]!=ks[1])]
        examples.append(dict(index=r["index"], key=r["key"], op=r["op"], seed=r["seed"], moves=ks,
                             probabilities=[p.tolist() for p in ps], observed=label, v=v))
    keys = ("detached","joint","joint_minus_detached","nll_detached","nll_joint","brier_detached",
            "brier_joint","forecast_distance","different_moves")
    metrics = dict(zip(keys, payoff.paired(examples), strict=True))
    league.write_locked(OUT/"branches.json", dict(fit=len(rows)-len(held), held=len(held), metrics=metrics, examples=examples))
    print("fitting",len(rows)-len(held),"held",len(held),metrics,flush=True)


@functools.lru_cache(maxsize=8)
def model(arm, seed):
    return data.read(OUT/f"{arm}-{seed}.json")


def policy(arm, seed, own, foe, audit=None):
    parent = study.policy(seed, own, foe)
    spec = model(arm, seed)
    def act(m, view, raw):
        def plan(*args):
            result, rec = study.mixed.search.capture(*args)
            b = study.describe(raw, seed, view, result, rec)
            if b is None:
                return result
            b["embeddings"] = {seed:b["embedding"]}
            k, _ = infer(b, seed, spec)
            if audit is not None:
                audit["eligible"] += 1
                audit["changed"] += int(k!=0)
            return dict(result, action=b["actions"][k])
        with patch.object(league, "plan", plan):
            return parent(m, view, raw)
    return act


def trial(task):
    with patch.object(payoff,"study",SCOPE), patch.object(payoff,"ARMS",ARMS), patch.object(payoff,"policy",policy):
        payoff.trial(task)


def select(jobs):
    with patch.object(payoff,"study",SCOPE), patch.object(payoff,"ARMS",ARMS), patch.object(payoff,"trial",trial):
        payoff.select(jobs)


def version(arm, seed):
    refs = [OUT/"fit-inputs.json", OUT/"selection.json", OUT/f"{arm}-{seed}.json",
            study.cross.incumbent.OUT/"versions"/f"modalreply-{seed}.json"]
    p = OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(p, {str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs})
    return p


def play(job):
    with patch.object(payoff,"study",SCOPE), patch.object(payoff,"policy",policy):
        payoff.play(job)


def report():
    assert all(int((RUN/f"{s}.status").read_text())==0 for s in ("fit","select","screen"))
    b, s, v = [data.read(OUT/f"{name}.json") for name in ("branches","selection","verified")]
    md = ["# A shared game-return loss for forecasting replies and choosing both allied commands", "",
          f"Both arms trained on {b['fit']} positions and were checked on {b['held']} positions from held-out rosters. The allied critic received identical natural and forced terminal outcomes. In the joint arm, the natural terminal error also updated the public opponent forecast. Each candidate still made one joint allied decision at a time.", "",
          "| Policy | Weighted score in 128 full games | Change vs incumbent, points [paired 95%] | Held-out reply Brier score |",
          "|---|---:|---:|---:|", f"| Frozen incumbent | {s['scores']['incumbent']:.2%} | Reference | — |"]
    for arm,title,key,metric in zip(ARMS,TITLES,("average","conditional"),("brier_detached","brier_joint"),strict=True):
        d=s["paired"][key]
        md.append(f"| {title} | {s['scores'][arm]:.2%} | {100*d['delta']:+.2f} [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}] | {b['metrics'][metric]['mean']:.3f} |")
    d=s["paired"]["conditional_minus_average"]
    md += ["",f"Passing the terminal gradient into the forecaster changed full-game score by {100*d['delta']:+.2f} points [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}] compared with detaching that gradient. The three-class Brier score measures the quality of the predicted probabilities. Lower is better.",
           "", f"On held-out positions the average total-variation distance between the two forecasts was {b['metrics']['forecast_distance']['mean']:.2%}. Their selected allied moves differed on {b['metrics']['different_moves']['mean']:.2%} of positions after equal weighting by opponent and matchup."]
    if v["screen"]:
        md += ["",f"The promoted arm scored {v['screen']['weighted_score']:.2%} on the separate 640-game development league."]
    else:
        md += ["","Neither arm reached the one-point improvement required for league promotion."]
    if v["confirmation"]:
        md += ["",f"The separate 1,280-game confirmation scored {v['confirmation']['weighted_score']:.2%}."]
    md += ["","[Protocol](protocol.md) · [All training positions, team assignments and fours](../sketch5-mb-joint-payoff/matrix.json) · [Held-out branch estimates and forecast quality](branches.json) · [Full-game scores and exact team matrix](selection.json) · [Frozen league team matrix](../sketch5-mb-contextual-reply-learning/team-matrices.json) · [Verified league result](verified.json)"]
    (OUT/"README.md").write_text("\n".join(md)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("fit","select","screen","report"))
    ap.add_argument("--jobs",type=int,default=14)
    args=ap.parse_args()
    data.init()
    if args.stage=="fit":
        fit()
    elif args.stage=="select":
        select(args.jobs)
    elif args.stage=="screen":
        arm=data.read(OUT/"selection.json")["selected"]
        with patch.object(evaluation,"OUT",OUT), patch.object(evaluation,"ARM",arm), patch.object(evaluation,"play",play), patch.object(evaluation,"version",version):
            evaluation.screen(args.jobs)
    else:
        report()

