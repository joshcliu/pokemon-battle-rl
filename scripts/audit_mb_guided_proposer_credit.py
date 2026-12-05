"""Pair the two learned proposal heads on the same 640 development games."""
from types import SimpleNamespace
from unittest.mock import patch

import mb_search_guided_heads as study

data,league,OUT=study.data,study.league,study.OUT


def main():
    gate=study.s.old.exp.games.gate
    engine=gate.incumbent.reference
    ev=study.heads.compare.panel.league_eval
    assert data.read(OUT/"selection.json")["selected"]==study.JOINT
    league.write_locked(OUT/"proposer-credit-lock.json",dict(
        official=study.JOINT,comparison=study.SEP,panel="screen",games=640,
        purpose="Paired attribution of joint versus separate training while the same frozen search policy executes. The comparison has no promotion or confirmation decision.",
        dependencies={str(p.relative_to(data.ROOT)):league.v1.filehash(p) for p in [OUT/"inputs.json",OUT/"selection.json",*[study.study.modelpath(s,a) for s in data.SEEDS for a in (study.study.SEPARATE,study.study.JOINT)]]}))
    with patch.object(engine,"pair",SimpleNamespace(OUT=OUT)),patch.object(engine,"version",study.version),patch.object(engine,"play",study.benchmark):
        engine.run(study.SEP,"screen",34)
    base=ev.verify(study.SEP,"screen",640);joint=ev.verify(study.JOINT,"screen",640)
    diff=ev.compare(ev.label(study.SEP),ev.label(study.JOINT),"screen",list(data.SEEDS))
    scores=[base["weighted_score"],joint["weighted_score"]]
    assert abs(scores[1]-scores[0]-diff["weighted_delta"])<1e-12
    league.write_locked(OUT/"proposer-credit.json",dict(scores=scores,paired=diff))
    low,high=diff["paired_95_ci"]
    text=["# What did joint training add to the proposer?","",
          f"The separately trained proposer scored {scores[0]:.2%} and the jointly trained proposer scored {scores[1]:.2%} with the same frozen search selector on all 640 development games. Their paired difference was **{100*diff['weighted_delta']:+.2f} points [{100*low:+.2f}, {100*high:+.2f}]**. This follow-up control was scheduled after the jointly trained player cleared 70% on development. It does not enter contender selection or the confirmation decision.","",
          "| Opponent | Joint training improved | Joint training worsened | Same outcome |","|---|---:|---:|---:|"]
    for op,row in diff["per_opponent"].items():
        text.append(f"| {op} | {row['improved']} | {row['regressed']} | {row['tied']} |")
    text+=["","[Pairing, seeds and native fours](../sketch5-mb-fallen-allies/frozen-team-matrix.md) · [All paired differences](proposer-credit.json) · [Comparison specification](proposer-credit-lock.json)"]
    (OUT/"proposer-credit.md").write_text("\n".join(text)+"\n");print("\n".join(text),flush=True)


if __name__=="__main__":
    data.init();main()

