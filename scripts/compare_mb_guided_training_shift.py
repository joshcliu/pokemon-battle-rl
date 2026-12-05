"""Extend the fixed separate-versus-joint proposer comparison to matched shifted games."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import mb_search_guided_heads as study
from verify_mb_search_guided_league import collect

data,league,OUT=study.data,study.league,study.OUT


def main():
    engine=study.s.old.exp.games.gate.incumbent.reference
    ev=study.heads.compare.panel.league_eval
    deps=[Path(__file__),OUT/"proposer-credit-lock.json",OUT/"proposer-credit.json",OUT/"verified.json",
          *[study.version(a,k) for a in (study.SEP,study.JOINT) for k in data.SEEDS]]
    league.write_locked(OUT/"shifted-proposer-control-lock.json",dict(separate=study.SEP,joint=study.JOINT,
        seeds=list(data.SEEDS),shifts=[5,9],games=1280,versions={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in deps},
        reason="Secondary comparison after the separate proposer scored higher on another 256 validation games. Reuse the jointly trained player and both 640-game score sets. The original study nomination and primary confirmation remain fixed."))
    with patch.object(engine,"pair",SimpleNamespace(OUT=OUT)),patch.object(engine,"version",study.version),patch.object(engine,"play",study.benchmark):
        engine.run(study.SEP,"full",44)
    with patch.dict(league.PANELS,{"confirmation":(5,9)}):
        diff=ev.compare(ev.label(study.SEP),ev.label(study.JOINT),"confirmation",list(data.SEEDS))
    g=[collect(ev.label(a),(5,9),1280) for a in (study.SEP,study.JOINT)]
    assert g[0].keys()==g[1].keys()
    weights=data.read(league.OUT/"weights.json")["weights"]
    stats=[];rates=[]
    for rows in g:
        counts={}
        rate=0.
        for op,w in weights.items():
            tally=Counter(r["reward"] for r in rows.values() if r["opponent"]==op)
            assert sum(tally.values())==256 and set(tally)<=set((-1,0,1))
            counts[op]=[tally[1],tally[0],tally[-1]]
            rate+=w*(tally[1]+.5*tally[0])/256
        stats.append(counts);rates.append(rate)
    np.testing.assert_allclose(rates[1]-rates[0],diff["weighted_delta"],rtol=0,atol=1e-12)
    np.testing.assert_allclose(rates[1],data.read(OUT/"verified.json")["confirmation"]["weighted_score"],rtol=0,atol=1e-12)
    matrix=["# Joint versus separate training on all shifted matchups","","The first two digits are leads. The remaining two digits give the back pair.","",
            "| Seed | Shift | Opponent | Our team | Their team | Our four | Their four | Seat | Simulator RNG | Separate / joint |",
            "|---:|---:|---|---|---|---|---|---|---:|---|"]
    for key,a in sorted(g[0].items()):
        b=g[1][key]
        assert all(a[t]==b[t] for t in ("seed","shift","sim","seat","own","foe","lineup","opp_lineup","direction","pair","opponent"))
        outcome=" / ".join({1:"W",0:"D",-1:"L"}[r["reward"]] for r in (a,b))
        matrix.append(f"| {a['seed']} | {a['shift']} | {a['opponent']} | {Path(a['own']).stem} | {Path(a['foe']).stem} | {a['lineup']} | {a['opp_lineup']} | {a['seat']} | {a['sim']} | {outcome} |")
    (OUT/"shifted-proposer-control-teams.md").write_text("\n".join(matrix)+"\n")
    league.write_locked(OUT/"shifted-proposer-control.json",dict(arms=[study.SEP,study.JOINT],rates=rates,counts=stats,difference=diff))
    dev=data.read(OUT/"proposer-credit.json")
    md=["# Does joint training help the proposer on shifted matchups?","",
        "Both players use the same final search selector. Only the proposer’s original training objective differs. This secondary comparison was scheduled after another 256-game panel favored the separate proposer. The original study nominated the jointly trained policy.","",
        "| Matched panel | Separately trained proposer | Jointly trained proposer | Joint minus separate, points [paired 95%] |",
        "|---|---:|---:|---:|"]
    for panel,pt,delta in (("640 development games",dev["scores"],dev["paired"]),("1,280 shifted games",rates,diff)):
        lo,hi=delta["paired_95_ci"]
        md.append(f"| {panel} | {pt[0]:.2%} | {pt[1]:.2%} | {100*delta['weighted_delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] |")
    md+=["","[All shifted matchups and submitted fours](shifted-proposer-control-teams.md) · [Fixed comparison and checkpoints](shifted-proposer-control-lock.json) · [Original nomination](README.md)"]
    (OUT/"shifted-proposer-control.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":
    data.init()
    main()

