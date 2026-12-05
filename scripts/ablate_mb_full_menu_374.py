"""Run the new joint proposer with the incumbent's final search choice."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import eval_mb_full_menu_374 as ev

training, full, study, data, league = ev.training, ev.full, ev.study, ev.data, ev.league
OUT, RUN = training.OUT, training.RUN
ARM = "fullmenu374proposeronly"


def lock():
    league.write_locked(OUT/"proposer-only-lock.json", study.h.j.manifest(
        [Path(__file__), OUT/"proposer-only-protocol.md", OUT/"inputs.json", OUT/"evaluation-lock.json"]))


def policy(seed, arm, own, foe, audit):
    assert arm == ARM
    with training.locations():
        proposer, _ = full.heads(ev.JOINT)
    player = study.Player(seed, own, foe, audit)
    def act(match, view, raw):
        menu = player.menu(match, view, raw, lambda x: full.proposer_pick(dict(alternate=True, x=x), proposer))
        audit["alternate_menu"] = audit.get("alternate_menu",0)+int(menu["used"])
        return menu["actions"][0]
    return act


def game(task):
    runner = study.s.old.exp.games
    with patch.object(runner, "RUN", RUN), patch.object(runner, "policy", policy):
        runner.game(task)


def games(jobs):
    league.write_locked(OUT/"proposer-only-games.json", study.h.j.manifest(
        [OUT/"proposer-only-lock.json", OUT/(ev.JOINT+".json"), OUT/"fit-lock.json"]))
    rows = data.read(OUT/"inputs.json")["matrix"]
    study.s.old.exp.pool(game, [(r, ARM) for r in rows if not ev.path(r, ARM).exists()], jobs)


def report():
    assert all((RUN/(k+".status")).read_text().strip()=="0" for k in ("proposer-lock","proposer-games","report"))
    for x in ("proposer-only-games.json","proposer-only-lock.json"):
        assert all(league.v1.filehash(data.ROOT/f)==h for f,h in data.read(OUT/x).items())
    arms = (ev.BASE, ev.JOINT, ARM)
    rows = []
    for r in data.read(OUT/"inputs.json")["matrix"]:
        g = [data.read(ev.path(r,a)) for a in arms]
        assert all(all(t[k] == v for k,v in r.items()) and t["lineup"]==g[0]["lineup"]
                   and t["opp_lineup"]==g[0]["opp_lineup"] for t in g)
        rows.append(dict(**r,lineup=g[0]["lineup"],opp_lineup=g[0]["opp_lineup"],
                         scores=[t["score"] for t in g],digests=[t["digest"] for t in g]))
    weights = data.read(league.OUT/"weights.json")["weights"]
    stats = full.primary.ev.statistics(rows, arms, weights)
    rec = data.read(OUT/"recount.json")
    for a in arms[:2]:
        np.testing.assert_allclose(stats["scores"][a],rec["scores"][a],rtol=0,atol=1e-12)
    raw = [data.read(ev.path(r,ARM)) for r in rows]
    wins, losses, draws = [sum(t["score"]==s for t in raw) for s in (1.,0.,.5)]
    assert wins+losses+draws==256
    point = sum(w*np.mean([t["score"] for t in raw if t["op"]==op]) for op,w in weights.items())
    np.testing.assert_allclose(point,stats["scores"][ARM],rtol=0,atol=1e-12)
    league.write_locked(OUT/"proposer-only.json", stats)
    md = ["# Use the new joint proposer and let search choose the final move", "",
          f"The additional policy won {wins}, drew {draws}, and lost {losses} of 256 matched games for a weighted score of {point:.2%}. The same jointly trained proposer supplied the shortlist to both players. Only the final move selector differed.", "",
          "| Paired comparison | Change, points [95%] | Improved | Worsened |", "|---|---:|---:|---:|"]
    for a in arms[:2]:
        effect=stats["paired"][ARM+"/"+a]
        md.append(f"| New proposer with ordinary choice vs {ev.TITLES[a]} | {full.primary.ev.display(effect)} | {effect['improved']} | {effect['worsened']} |")
    md+=["","[Primary comparison](README.md) · [Registered ablation](proposer-only-protocol.md) · [Fixture-level results](proposer-only.json)"]
    (OUT/"proposer-only.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("lock","games","report"))
    p.add_argument("--jobs",type=int,default=36)
    a=p.parse_args()
    data.init()
    if a.stage=="games":games(a.jobs)
    elif a.stage=="report":report()
    else:lock()

