"""Test whether roster-order averaging for the enemy forecast improves complete games."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import mb_roster_order_forecast as forecast
import eval_mb_wide_partner_credit as wide_eval

study, exp, data, league = wide_eval.study, wide_eval.exp, wide_eval.data, wide_eval.league
OUT, RUN = forecast.OUT, forecast.RUN
ARM = "publicrosterensemble"


def policy(seed, arm, own, foe, audit):
    assert arm == ARM
    parent = study.inc.policy(seed, own, foe, "modalreply")
    def play(match, view, raw):
        def predict(*args):
            audit["ensemble_calls"] = audit.get("ensemble_calls", 0) + 1
            return forecast.encodings(*args)
        with patch.object(data.context.ei, "public_beliefs", predict):
            return parent(match, view, raw)
    return play


def path(r):
    return RUN / "games" / ARM / f"{r['index']}-{r['direction']}.json"


def game(task):
    with patch.object(exp.games, "RUN", RUN), patch.object(exp.games, "policy", policy):
        exp.games.game(task)


def select(jobs):
    assert data.read(OUT / "forecast.json")["passed"]
    source = study.OUT / "inputs.json"
    matrix = data.read(source)["matrix"]
    refs = [Path(__file__), Path(forecast.__file__), source, OUT/"forecast.json", OUT/"game-protocol.md", study.OUT/"incumbent-lock.json",
            *[study.inc.OUT / "versions" / f"modalreply-{s}.json" for s in data.SEEDS]]
    league.write_locked(OUT/"game-lock.json",dict(matrix=matrix,hashes={str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in refs}))
    exp.pool(game, [(r,ARM) for r in matrix if not path(r).exists()], jobs)
    rows=[]
    for r in matrix:
        old=data.read(wide_eval.path(r,"incumbent"))
        new=data.read(path(r))
        assert all(old[k]==new[k] for k in (*r,"lineup","opp_lineup"))
        rows.append(dict(**r,lineup=old["lineup"],opp_lineup=old["opp_lineup"],scores=[old["score"],new["score"]],
                         digests=[old["digest"],new["digest"]],calls=new["audit"].get("ensemble_calls",0)))
    rng=np.random.default_rng(57200611)
    mean=np.zeros(2);draws=np.zeros((24000,2));by={}
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        group=[r for r in rows if r["op"]==op]
        pairs=np.array([np.mean([r["scores"] for r in group if r["index"]==i],0) for i in sorted({r["index"] for r in group})])
        by[op]=pairs.mean(0).tolist()
        mean+=w*pairs.mean(0)
        draws+=w*pairs[rng.integers(len(pairs),size=(len(draws),len(pairs)))].mean(1)
    contrast=wide_eval.stats.contrast(draws,mean,1,0)
    assert sum(r["calls"] for r in rows)>0
    league.write_locked(OUT/"selection.json",dict(selected=ARM if contrast["delta"]>=.01-1e-12 else None,
           scores=dict(zip(("incumbent",ARM),mean.tolist(),strict=True)),paired={ARM:contrast},fixtures=rows,by_opponent=by))
    print(mean.tolist(),contrast,flush=True)


def version(arm,seed):
    files=[OUT/"game-lock.json",OUT/"selection.json",study.inc.OUT/"versions"/f"modalreply-{seed}.json"]
    file=OUT/"versions"/f"{arm}-{seed}.json"
    league.write_locked(file,{str(f.relative_to(data.ROOT)):league.v1.filehash(f) for f in files})
    return file


def league_game(t):
    arm, task=t
    if arm=="parent":
        return study.inc.ev.play(t)
    def factory(mode,seed,own,foe,role,checkpoint=None):
        if role=="candidate":
            return policy(seed,arm,own,foe,{})
        return data.context.ORIGINAL(mode,seed,own,foe,role,checkpoint)
    with patch.object(league,"battle_policy",factory):
        league.play(task)


def screen(jobs):
    gate=exp.games.gate
    with patch.object(gate,"OUT",OUT),patch.object(gate,"ARM",ARM),patch.object(gate,"version",version),patch.object(gate,"play",league_game):
        gate.screen(jobs)


def report():
    s=data.read(OUT/"selection.json");v=data.read(OUT/"verified.json")
    result=s["paired"][ARM]
    lo,hi=result["interval"]
    scores=s["scores"]
    ways=[sum(r["scores"][1]>r["scores"][0] for r in s["fixtures"]),sum(r["scores"][1]<r["scores"][0] for r in s["fixtures"])]
    g=sum(r["calls"] for r in s["fixtures"])
    md=["# Can a better public BC forecast improve full-game play?","",
        f"The incumbent scored **{scores['incumbent']:.2%}** and the challenger scored **{scores[ARM]:.2%}** on 128 matched full games. The weighted change was {100*result['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]. The challenger improved {ways[0]} outcomes and worsened {ways[1]}.","",
        f"The player used six public roster encodings on {g} forecast calls. It retained the incumbent’s learned correction on top of the BC logits, eight simulated worlds, eight allied candidates, three simulated turns and native preview.",""]
    if v["screen"]:
        md.append(f"The frozen 640-game score was {v['screen']['weighted_score']:.2%}.")
    else:
        md.append("The change fell below the one-point threshold for the frozen league.")
    if v["confirmation"]:
        md.append(f"Independent 1,280-game confirmation scored {v['confirmation']['weighted_score']:.2%}.")
    md+=["","[Public forecast result](README.md) · [Rules](game-protocol.md) · [All 128 fixtures, fours, seats and scores](selection.json) · [League verification](verified.json)"]
    (OUT/"full-games.md").write_text("\n".join(md)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("select","screen","report"));p.add_argument("--jobs",type=int,default=16)
    args=p.parse_args(); data.init()
    if args.stage=="select":select(args.jobs)
    elif args.stage=="screen":screen(args.jobs)
    else:report()

