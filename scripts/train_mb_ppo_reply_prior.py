"""Calibrate a public PPO opponent prior, then test the resulting allied planner in full games."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_ppo_reply_prior as study
import mb_partner_proposals as evaluation
import train_mb_joint_response as response

data, league = study.data, study.league
base = response.base
incumbent = evaluation.incumbent
ARM = "pporeplyprior"
GRID = (0., .25, .5, .75, 1.)


def prior_bank(bank):
    archived = data.read(data.OUT/"data.json")["fixtures"]
    collected = data.read(study.OUT/"collection.json")["games"]
    expected = {(r["index"], r["rep"]): r["sha256"] for r in collected}
    prior = torch.zeros_like(bank["prior"])
    early = []
    for r in archived:
        path = study.path(r, r["rep"])
        assert league.v1.filehash(path) == expected.pop((r["index"], r["rep"]))
        packet, source = data.load_gzip(path), data.load_gzip(data.filename(r, r["rep"]))
        assert packet["sim"] == source["sim"]
        for p, row in zip(packet["rows"], source["rows"], strict=True):
            i = len(early)
            assert (p["request"], p["turn"]) == (row["request"], row["turn"])
            assert bank["fixture"][i] == r["index"]
            k = p["prior"].shape[-1]
            np.testing.assert_array_equal(bank["ids"][i, :, :, :k].numpy(), row["ids"])
            prior[i, :, :, :k] = torch.from_numpy(p["prior"])
            early.append(p["turn"] <= 2)
    assert not expected and len(early) == len(bank["held"])
    return prior.float() - bank["prior"].float(), torch.tensor(early)


def fixture_loss(loss, indices, bank, weights):
    groups = {}
    for i, value in zip(indices.tolist(), loss.tolist(), strict=True):
        op = data.league.OPPONENTS[int(bank["op"][i])]
        groups.setdefault(op, {}).setdefault(int(bank["fixture"][i]), []).append(value)
    return sum(w * np.mean([np.mean(v) for v in groups[op].values()]) for op, w in weights.items())


@torch.no_grad()
def fit():
    lock()
    bank = base.bank()
    diff, early = prior_bank(bank)
    weights = data.read(league.OUT/"weights.json")["weights"]
    models = []
    for seed in data.SEEDS:
        score = response.logits(bank, seed)
        temp = data.read(base.checkpoint(seed))["temperature"]
        models.append((score, temp))
    curves = {}
    blend = {}
    for phase, mask in (("early", early), ("late", ~early)):
        indices = (~bank["held"] & bank["support"] & mask).nonzero().flatten()
        losses = []
        for alpha in GRID:
            values = []
            for score, temp in models:
                terms = []
                for ix in indices.split(64):
                    z = score[ix] + (temp*alpha)*diff[ix]
                    p = base.target_prob(z, bank["ids"][ix], bank["y"][ix])
                    terms.extend((-p.clamp_min(1e-20).log()).tolist())
                values.append(fixture_loss(torch.tensor(terms), indices, bank, weights))
            losses.append(float(np.mean(values)))
        curves[phase] = losses
        blend[phase] = GRID[int(np.argmin(losses))]
    held = bank["held"].nonzero().flatten()
    alpha = torch.where(early, blend["early"], blend["late"])[:, None, None, None]
    metrics = {}
    for label, mult in (("bc", 0.), ("fitted", 1.)):
        evaluations = []
        for score, temp in models:
            nll, top = [], []
            for ix in held.split(32):
                ids, y = bank["ids"][ix], bank["y"][ix]
                z = score[ix] + (mult*temp)*alpha[ix]*diff[ix]
                p = base.target_prob(z, ids, y)
                nll.extend((-p.clamp_min(1e-20).log()).tolist())
                guess = base.dense_probs(z, ids).flatten(1).argmax(1)
                top.extend(((guess == 47*y[:,0]+y[:,1]) & bank["support"][ix]).float().tolist())
            usable = bank["support"][held]
            evaluations.append((fixture_loss(torch.tensor(nll)[usable], held[usable], bank, weights),
                                fixture_loss(torch.tensor(top), held, bank, weights)))
        metrics[label] = dict(zip(("nll", "exact_pair"), np.mean(evaluations, axis=0).tolist()))
    league.write_locked(study.OUT/"fitted.json", dict(blend=blend, grid=GRID, fitting_nll=curves,
        validation=metrics, held_rows=len(held), supported=int(bank["support"][held].sum())))
    print(blend, metrics, flush=True)


def lock():
    files = [Path(__file__), study.OUT/"inputs.json", study.OUT/"collection.json", Path(response.__file__),
             Path(base.__file__), Path(evaluation.__file__),
             *[incumbent.OUT/"versions"/f"modalreply-{s}.json" for s in data.SEEDS]]
    league.write_locked(study.OUT/"fit-inputs.json", {str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files})


def policy(seed, own, foe):
    ordinary = incumbent.policy(seed, own, foe, "modalreply")
    blend = data.read(study.OUT/"fitted.json")["blend"]
    study.proxy()
    def mix(bc, ppo, turn):
        return torch.lerp(bc, ppo, blend["early" if turn <= 2 else "late"])
    def act(match, view, raw):
        with patch.object(data.context.ei, "public_beliefs", lambda *a:study.intercept(*a, mix)):
            return ordinary(match, view, raw)
    return act


@torch.no_grad()
def trial(task):
    r, j, _ = task
    dest = evaluation.trial_file(r,j)
    if dest.exists():
        return
    control = data.read(incumbent.trial_path("modalreply",r,j))
    assert all(r[k]==control[k] for k in r)
    sim = control["sim"]
    blend = data.read(study.OUT/"fitted.json")["blend"]
    if any(blend.values()):
        actor = policy(r["seed"], r["own"], r["foe"])
        m = data.Match()
        league.league_opponent(m,r["op"],r["own"],r["foe"])
        m.reset(r["own"],r["foe"],sim,r["seat"],preview="native")
        assert (m.lineup,m.opponent.lineup)==(control["lineup"],control["opp_lineup"])
        torch.manual_seed(sim+700000000)
        while True:
            done,reward=m.step(actor(m,m.view,data.batch_obs(m.obs())))
            if done:break
    else:
        reward=control["reward"]
    league.v1.save(dest,dict(**r,rep=j,sim=sim,lineup=control["lineup"],opponent_lineup=control["opp_lineup"],
        reward=reward,control=control["reward"]))


def select(jobs):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context
    fixtures = [r for r in data.fixture_bank() if r["validation"]]
    tasks = [(r,j,False) for r in fixtures for j in (0,1)]
    with ProcessPoolExecutor(jobs,mp_context=get_context("spawn"),initializer=data.init) as pool:
        fs=[pool.submit(trial_with_path,t) for t in tasks]
        for n,f in enumerate(as_completed(fs),1):
            f.result()
            if n%32==0:print(n,"/",len(fs),flush=True)
    with patch.object(evaluation,"RUN",study.RUN):
        rows=[data.read(evaluation.trial_file(r,j)) for r,j,_ in tasks]
    weights=data.read(league.OUT/"weights.json")["weights"]
    scores=np.zeros(2);boot=np.zeros(20000);rng=np.random.default_rng(79821064)
    for op,w in weights.items():
        x=np.array([np.mean([[(g["control"]+1)/2,(g["reward"]+1)/2] for g in rows if g["index"]==r["index"]],0)
                    for r in fixtures if r["op"]==op])
        scores+=w*x.mean(0);d=x[:,1]-x[:,0]
        boot+=w*d[rng.integers(len(d),size=(len(boot),len(d)))].mean(1)
    assert np.isclose(scores[0],data.read(incumbent.OUT/"selection.json")["scores"]["modalreply"])
    delta=float(scores[1]-scores[0])
    league.write_locked(study.OUT/"selection.json",dict(control=scores[0],candidate=scores[1],delta=delta,
        interval=np.quantile(boot,[.025,.975]).tolist(),selected=bool(delta>=.01),fixtures=rows))
    print(scores,delta,flush=True)


def trial_with_path(task):
    with patch.object(evaluation,"RUN",study.RUN):
        trial(task)


def version(arm,seed):
    files=[study.OUT/"fit-inputs.json",study.OUT/"fitted.json",study.OUT/"selection.json",
           incumbent.OUT/"versions"/f"modalreply-{seed}.json"]
    dest=study.OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(dest,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files})
    return dest


def play(job):
    arm,t=job
    if arm=="parent":return incumbent.ev.play(job)
    def factory(mode,seed,own,foe,role,checkpoint=None):
        if role!="candidate":return data.context.ORIGINAL(mode,seed,own,foe,role,checkpoint)
        return policy(seed,own,foe)
    with patch.object(league,"battle_policy",factory):league.play(t)


def report():
    for stage in ("smoke","collect","fit","select","screen"):
        assert int((study.RUN/f"{stage}.status").read_text())==0
    fitted=data.read(study.OUT/"fitted.json");s=data.read(study.OUT/"selection.json");v=data.read(study.OUT/"verified.json")
    b,f=fitted["validation"]["bc"],fitted["validation"]["fitted"]
    md=["# Predict opposing joint commands with a PPO battle policy","",
        f"On 256 fitting matchups the selected PPO weights were {fitted['blend']['early']:.0%} on turns 1–2 and {fitted['blend']['late']:.0%} thereafter. The rest of the move prior came from BC. The same frozen seed-4 round-2 PPO transformer supplied every opponent forecast.",
        "",f"On {fitted['held_rows']:,} decisions from 64 separate validation matchups, exact-pair accuracy moved from {b['exact_pair']:.2%} to {f['exact_pair']:.2%}. Supported joint log loss moved from {b['nll']:.3f} to {f['nll']:.3f} across {fitted['supported']} decisions. Each metric averages over the four deployment seeds and weights fixtures equally within opponent.",
        "",f"On 128 full validation games the incumbent scored {s['control']:.2%} and the calibrated policy scored {s['candidate']:.2%}. The paired change was {100*s['delta']:+.2f} points [95% interval {100*s['interval'][0]:+.2f}, {100*s['interval'][1]:+.2f}]."]
    if v["screen"]:
        md+=["",f"The 640-game frozen league score was {v['screen']['weighted_score']:.2%}."]
    else:md+=["","The full-game change fell below the one-point promotion threshold."]
    if v["confirmation"]:md+=["",f"The independent 1,280-game score was {v['confirmation']['weighted_score']:.2%}."]
    md+=["","[Protocol](protocol.md) · [Public forecast fit](fitted.json) · [Exact validation teams, seats, native fours and outcomes](selection.json) · [Exact league fixtures](../sketch5-mb-contextual-reply-learning/team-matrices.json) · [Verified league outcome](verified.json)"]
    (study.OUT/"README.md").write_text("\n".join(md)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=("fit","select","screen","report"))
    parser.add_argument("--jobs",type=int,default=19);args=parser.parse_args();data.init()
    if args.stage=="fit":fit()
    elif args.stage=="select":select(args.jobs)
    elif args.stage=="report":report()
    else:
        with patch.object(evaluation,"OUT",study.OUT),patch.object(evaluation,"ARM",ARM),patch.object(evaluation,"version",version),patch.object(evaluation,"play",play):
            evaluation.screen(args.jobs)

