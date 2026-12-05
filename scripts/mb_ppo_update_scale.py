"""Evaluate the magnitude of a joint PPO update on unused fitting draws, then full games."""
import argparse
import functools
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import mb_ppo_shortlist as placement
import resume_mb_actor_targets as recovery


actor, data, league, gate, inc = placement.actor, placement.data, placement.league, placement.gate, placement.inc
NAME = "sketch5-mb-ppo-step-size"
RUN, OUT = data.ROOT / "runs" / NAME, data.ROOT / "results" / NAME
SCALES = (1, 4, 16, 64)
LABEL = "scaledpairedppo"


def lock():
    files = [Path(__file__), OUT / "protocol.md", actor.OUT / "inputs.json", placement.OUT / "inputs.json"]
    schedule = {}
    for s in data.SEEDS:
        rows = []
        for u in actor.manifest()["rounds"][str(s)]:
            for r in u["roots"]:
                i = r["index"]
                check = int.from_bytes(hashlib.sha256(f"paired-ppo-scale-v1/{i}".encode()).digest()[:8], "big") % 3 == 0
                assert not actor.study.root(i)["validation"]
                fresh = sorted(set(range(8)) - set(r["draws"]))
                assert len(fresh) == 6
                rows.append(dict(index=i, key=r["key"], op=r["op"], check=check, draws=fresh))
        assert len(rows) == len({(r["index"], r["key"]) for r in rows}) == 152
        schedule[str(s)] = rows
    league.write_locked(OUT / "inputs.json", dict(scales=SCALES, schedule=schedule,
                        files={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in files}))


@torch.no_grad()
def fit():
    bank = data.read(actor.breadth.base.source.OUT / "natural.json")["outcomes"]
    schedule = data.read(OUT / "inputs.json")["schedule"]
    seed_results, records = [], []
    for s in data.SEEDS:
        base = actor.frozen(s, placement.TARGET, 0)
        fitted = actor.frozen(s, placement.TARGET, actor.UPDATES)
        rows = []
        for r in schedule[str(s)]:
            i, k = r["index"], r["key"]
            frame = data.load_gzip(actor.rootfile(i))[k][s]
            y = np.array(bank[f"{i}-{k}"])[r["draws"]].mean(0)
            z0 = base([frame])[0][0].double() / actor.TEMP
            z1 = fitted([frame])[0][0].double() / actor.TEMP
            ref = z0.log_softmax(0)
            v, kl = [], []
            for scale in SCALES:
                p = (z0 + scale * (z1-z0)).log_softmax(0)
                v.append(float(p.exp().numpy() @ y))
                kl.append(float(torch.dot(p.exp(),p-ref)))
            rows.append(dict(**r, seed=s, values=v, kl=kl))
        parts = []
        for check in (False,True):
            part = []
            for opp in league.OPPONENTS[-2:]:
                groups = {}
                for r in rows:
                    if r["op"] == opp and r["check"] == check:
                        groups.setdefault(r["index"], []).append([r["values"], r["kl"]])
                assert groups
                part.append(np.mean([np.mean(g,0) for g in groups.values()],0))
            parts.append(np.mean(part,0))
        seed_results.append(parts)
        records.extend(rows)
    stats = np.mean(seed_results,0)
    eligible = [k for k in range(4) if k==0 or stats[0,1,k]<=.03]
    best = max(eligible,key=lambda k:stats[0,0,k])
    gain = stats[1,0,best]-stats[1,0,0]
    result = dict(scale=SCALES[best], gain=float(gain), advance=bool(best and gain>=.0025), scores=stats.tolist(),
                  checkpoints={str(actor.ckpt(s,placement.TARGET,actor.UPDATES).relative_to(data.ROOT)):
                               league.v1.filehash(actor.ckpt(s,placement.TARGET,actor.UPDATES)) for s in data.SEEDS}, rows=records)
    league.write_locked(OUT/"fit.json",result)
    print(result["scale"],result["gain"],result["advance"],stats,flush=True)


@functools.lru_cache(maxsize=8)
def scaled_head(seed, factor):
    q0, ex0 = actor.ctx.trained(seed)
    model = actor.frozen(seed,placement.TARGET,actor.UPDATES)
    def head(tokens, raw, pairs, phi, ex):
        assert ex is ex0
        v0 = q0(tokens,raw,pairs,phi,ex)
        v1 = model.head(actor.ctx.contextual(model.encoder, raw),raw,pairs,phi,model.encoder)
        return v1 if factor==1 else v0 + factor * (v1-v0)
    return head, ex0


def policy(seed, arm, own, foe, audit):
    if arm == "unscaledcheck":
        factor = 1
    else:
        assert arm == LABEL
        factor = data.read(OUT/"fit.json")["scale"]
    head, encoder = scaled_head(seed, factor)
    with patch.object(actor.ctx,"trained",lambda _: (head,encoder)):
        return inc.policy(seed,own,foe,"modalreply")


def game(task):
    with patch.object(placement,"policy",policy), patch.object(placement,"RUN",RUN):
        placement.game(task)


def game_path(r, a):
    return RUN / "games" / a / f"{r['index']}-{r['direction']}.json"


def evaluate(jobs):
    fitted = data.read(OUT/"fit.json")
    matrix = data.read(placement.OUT/"inputs.json")["matrix"]
    if not fitted["advance"]:
        league.write_locked(OUT/"selection.json",dict(selected=False, scores=None))
        return
    ids = sorted({r["op"] for r in matrix})
    checks = [next(r for r in matrix if r["op"]==o and r["direction"]==j) for o in ids for j in (0,1)]
    tasks = [(r,"unscaledcheck") for r in checks] + [(r,LABEL) for r in matrix]
    pending=[t for t in tasks if not game_path(*t).exists()]
    with patch.object(actor,"init",recovery.init):
        actor.pool(game,pending,jobs)
    for r in checks:
        g = data.read(game_path(r,"unscaledcheck"))
        original = data.read(placement.path(r,placement.TARGET))
        assert all(g[k]==original[k] for k in ("digest","score","lineup","opp_lineup","turns"))
    rows = []
    for r in matrix:
        orig = data.read(placement.archived.path(r,"incumbent"))
        raw = data.read(placement.path(r,placement.TARGET))
        g = data.read(game_path(r,LABEL))
        assert all(raw[k]==orig[k]==g[k] for k in (*r.keys(),"lineup","opp_lineup"))
        rows.append(dict(**r,lineup=g["lineup"],opp_lineup=g["opp_lineup"],scores=[orig["outcome"],raw["score"],g["score"]]))
    rng = np.random.default_rng(79209333)
    boot = np.zeros((20000,3))
    avg = np.zeros(3)
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        groups = {}
        for r in rows:
            if r["op"]==op:
                groups.setdefault(r["index"],[]).append(r["scores"])
        x=np.array([np.mean(v,0) for v in groups.values()])
        avg+=w*x.mean(0)
        boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    names=("incumbent","unscaled",LABEL)
    result=dict(selected=bool(avg[2]-max(avg[:2])>=.01),scores=dict(zip(names,avg.tolist(),strict=True)),
                intervals={name:np.quantile(boot[:,2]-boot[:,i],[.025,.975]).tolist() for i,name in enumerate(names[:2])},fixtures=rows)
    league.write_locked(OUT/"selection.json",result)
    print(result["scores"],result["selected"],flush=True)


def version(arm, seed):
    files=[OUT/"inputs.json",OUT/"fit.json",OUT/"selection.json",actor.ckpt(seed,placement.TARGET,actor.UPDATES)]
    dest=OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(dest,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files})
    return dest


def play(job):
    arm, task=job
    if arm=="parent":
        return inc.ev.play(job)
    def factory(mode,seed,own,foe,role,checkpoint=None):
        if role!="candidate":
            return data.context.ORIGINAL(mode,seed,own,foe,role,checkpoint)
        return policy(seed,arm,own,foe,{})
    with patch.object(league,"battle_policy",factory):
        league.play(task)


def report():
    assert all(int((RUN/f"{step}.status").read_text())==0 for step in ("lock","fit","select","screen"))
    f,s,checked=[data.read(OUT/(k+".json")) for k in ("fit","selection","verified")]
    z=np.array(f["scores"])
    lines=["# Does increasing the size of the joint PPO update help?", "",
           "Each multiplier changed the size of PPO's learned residual in joint-command logits. Selection used six unused terminal draws per command from fitting rosters. The two draw sets were disjoint within each trained seed. The table gives the expected conditional branch win score at the four permitted move pairs.", "",
           "| Multiplier | Calibration score | Reserved fixture score | Calibration KL, nats |","|---:|---:|---:|---:|"]
    for k,m in enumerate(SCALES):
        lines.append(f"| {m} | {z[0,0,k]:.2%} | {z[1,0,k]:.2%} | {z[0,1,k]:.4f} |")
    lines+=["",f"The chosen multiplier was {f['scale']}. Its gain over ordinary PPO on reserved fitting fixtures was {100*f['gain']:+.2f} percentage points."]
    if s["scores"]:
        lines+=["",f"On 256 matched full games the incumbent scored {s['scores']['incumbent']:.2%}, unscaled PPO scored {s['scores']['unscaled']:.2%}, and scaled PPO scored {s['scores'][LABEL]:.2%}."]
    else:
        lines+=["","The scaling rule fell short of the predeclared gate for playing the 256-game comparison."]
    if checked["screen"]:
        lines+=["",f"The frozen 640-game league score was {checked['screen']['weighted_score']:.2%}."]
    if checked["confirmation"]:
        lines+=["",f"The independent 1,280-game confirmation score was {checked['confirmation']['weighted_score']:.2%}."]
    lines+=["","[Protocol](protocol.md) · [Per-seed fitting positions and draw IDs](inputs.json) · [Calibration and held-out fitting-fixture results](fit.json) · [Exact full-game matrix](../sketch5-mb-ppo-shortlist/inputs.json) · [Evaluation outcome](selection.json) · [League verification](verified.json)"]
    (OUT/"README.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("lock","fit","select","screen","report"))
    p.add_argument("--jobs",type=int,default=16)
    args=p.parse_args()
    data.init()
    if args.stage=="lock":lock()
    elif args.stage=="fit":fit()
    elif args.stage=="select":evaluate(args.jobs)
    elif args.stage=="report":report()
    else:
        with patch.object(gate,"OUT",OUT),patch.object(gate,"ARM",LABEL),patch.object(gate,"version",version),patch.object(gate,"play",play):
            gate.screen(args.jobs)

