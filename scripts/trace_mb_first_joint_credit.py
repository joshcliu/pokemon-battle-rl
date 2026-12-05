"""Trace the effect of joint target assignment while holding both deployed heads enabled."""
import argparse
from pathlib import Path
from unittest.mock import patch

import audit_mb_fallen_allies as replay
import mb_first_joint_credit as trial

data, league, RUN, OUT = trial.data, trial.league, trial.RUN, trial.OUT


def path(r):
    return RUN/"paired-traces"/f"{r['index']}-{r['direction']}.json"


def trace(r):
    with patch.object(replay, "study", trial):
        a, ha, left = replay.run(r, trial.INDEPENDENT)
        b, hb, right = replay.run(r, trial.BOTH)
        assert [ha, hb] == [r["digests"][1], r["digests"][4]]
        assert [a, b] == [r["scores"][1], r["scores"][4]]
        i, j = next((x, y) for x, y in zip(left, right) if x["action"] != y["action"])
        assert (i["step"], i["digest"]) == (j["step"], j["digest"])
        single, _, _ = replay.run(r, trial.INDEPENDENT, j)
    league.write_locked(path(r), dict(index=r["index"], direction=r["direction"], own=r["own"], foe=r["foe"],
                        seed=r["seed"], sim=r["sim"], op=r["op"], seat=r["seat"], lineup=r["lineup"],
                        opp_lineup=r["opp_lineup"], independent=i, coupled=j, scores=[a, single, b], digests=[ha, hb]))


def main(jobs):
    rows = data.read(OUT/"selection.json")["fixtures"]
    changed = [r for r in rows if r["digests"][1] != r["digests"][4]]
    trial.study.s.old.exp.pool(trace, [r for r in changed if not path(r).exists()], jobs)
    cases = [data.read(path(r)) for r in changed]
    games = []
    for r in rows:
        a, b = r["scores"][1], r["scores"][4]
        if path(r).exists():
            v = data.read(path(r))
            assert v["digests"] == [r["digests"][1], r["digests"][4]] and v["scores"][::2] == [a, b]
            one = v["scores"][1]
        else:
            assert a == b and r["digests"][1] == r["digests"][4]
            one = a
        games.append(dict(r, scores=[a, one, b]))
    stats = trial.primary.ev.statistics(games, ("separate", "first", "joint"), data.read(league.OUT/"weights.json")["weights"])
    improved = sum(v["scores"][2] > v["scores"][0] for v in cases)
    worsened = sum(v["scores"][2] < v["scores"][0] for v in cases)
    md = ["# Where did coordinating both training targets change play?", "",
          f"The independently trained and two-way-trained pairs submitted identical complete input transcripts on {len(rows)-len(changed)} of {len(rows)} fixtures. Different transcripts coincided with {improved} improved and {worsened} worsened final outcomes. We reproduced both complete native transcripts for every changed game. A third replay applies only the first different physical order, then gives the battle back to the independently trained policy.", "",
          f"Independent training scored {stats['scores']['separate']:.2%}. Applying just the first changed move scored {stats['scores']['first']:.2%}, and using the jointly trained pair throughout scored {stats['scores']['joint']:.2%}. The paired single-intervention effect was {trial.primary.ev.display(stats['paired']['first/separate'])} points. The additional effect of using the new policy after that was {trial.primary.ev.display(stats['paired']['joint/first'])} points.", "",
          "The table shows the first improved, first worsened and first changed-but-equal fixture in the registered schedule wherever such a fixture exists. Scores use 1 for a win and 0.5 for a draw. Each move pair is in native simulator notation.", "",
          "| Our roster / opposing roster | Opponent, turn | Our active pair | Their active pair | Independent moves | Two-way moves | Independent / first intervention / two-way |",
          "|---|---|---|---|---|---|---:|"]
    for sign in (1, -1, 0):
        case = next((v for v in cases if ((v["scores"][2]>v["scores"][0])-(v["scores"][2]<v["scores"][0])) == sign), None)
        if case:
            a, b = case["independent"], case["coupled"]
            active = [v or "empty" for v in a["active"]]
            md.append(f"| {Path(case['own']).stem} / {Path(case['foe']).stem} | {case['op']}, {a['turn']} | {' + '.join(active[:2])} | {' + '.join(active[2:])} | {a['order']} | {b['order']} | {' / '.join(f'{v:g}' for v in case['scores'])} |")
    md += ["", "[Matched heads](README.md) · [All changed games and native moves](replays.json) · [All rosters and submitted fours](../"+trial.study.NAME+"/teams.md)"]
    league.write_locked(OUT/"replays.json", dict(changed=len(cases), improved=improved, worsened=worsened,
                        scores=stats["scores"], paired=stats["paired"], traces=cases))
    (OUT/"replays.md").write_text("\n".join(md)+"\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=24)
    a = ap.parse_args()
    data.init()
    main(a.jobs)

