"""Report the locked full-game replication and training-only paired-return diagnostic."""
from collections import Counter
from pathlib import Path

import numpy as np

import mb_critic_trust_replication as s

OUT, RUN = s.OUT, s.RUN
TITLES = {s.BASE: "Ordinary search", s.LINEAR: "Linear chooser", s.HYBRID: "Frozen hybrid",
          s.TRUST: "Learned trust rule"}
display = s.critic.full.primary.ev.display


def team_matrix(training, fixtures):
    names = s.study.c.replication.ev.names
    lines = ["# Team assignments and native preview", "",
             "The four slot numbers are in submission order. The first two are the leads.", "",
             "| Stage | Index | Model seed | Opponent | Our six | Their six | Our four | Their four | Seat | Battle seed |",
             "|---|---:|---:|---|---|---|---|---|---|---:|"]
    rosters = set()
    for label, rows in (("Calibration",training),("Evaluation",fixtures)):
        for r in rows:
            own, foe = (Path(r[k]).stem for k in ("own","foe"))
            lines.append(f"| {label} | {r['index']} | {r['seed']} | {r['op']} | {own} | {foe} | {r['lineup']} | {r['opp_lineup']} | {r['seat']} | {r['sim']} |")
            rosters.update((r["own"],r["foe"]))
    lines.extend(["", "| Roster | Slot 1 | Slot 2 | Slot 3 | Slot 4 | Slot 5 | Slot 6 |",
                  "|---|---|---|---|---|---|---|"])
    for path in sorted(rosters):
        lines.append("| "+" | ".join((Path(path).stem,*names(path)))+" |")
    (OUT/"teams.md").write_text("\n".join(lines)+"\n")


def decision_diagnostic(schedule, calibration):
    """Compare observable rules and a training-only selector on independent terminal draws."""
    by_index = {r["index"]: r for r in calibration}
    weights = s.data.read(s.league.OUT/"weights.json")["weights"]
    rng = np.random.default_rng(31708251)
    point = np.zeros(4)
    boot = np.zeros((16000,4))
    for seed in s.data.SEEDS:
        for op,mass in weights.items():
            cell = [r for r in schedule if r["op"] == op and r["seed"] == seed]
            observed = np.zeros((len(cell),4))
            for j,row in enumerate(cell):
                if row["index"] not in by_index:
                    continue
                r = by_index[row["index"]]
                outcomes = np.asarray(r["outcomes"])
                delta = outcomes[:,1] - outcomes[:,0]
                # Break ties in favor of linear. Score the chosen move on the fourth draw.
                held_gain = np.mean(delta * (delta.sum() - delta > 0))
                observed[j] = [1, delta.mean(), r["gain"]*(r["held_prediction"]>0.01), held_gain]
            share = mass / len(s.data.SEEDS)
            point += share * observed.mean(0)
            sample = rng.integers(len(cell),size=(len(boot),len(cell)))
            boot += share * observed[sample].mean(1)
    point = point[1:] / point[0]
    boot = boot[:,1:] / boot[:,:1]
    effects = {key:dict(delta=float(point[j]),interval=np.quantile(boot[:,j],[.025,.975]).tolist())
               for j,key in enumerate(("always_neural","held_gate","paired_draw_selector"))}
    s.league.write_locked(OUT/"decision-diagnostic.json",effects)
    return ["", "| Rule at one training disagreement | Terminal score gain over linear, points [95%] |",
            "|---|---:|", f"| Always use the neural replacement | {display(effects['always_neural'])} |",
            f"| Roster-excluded trust rule | {display(effects['held_gate'])} |",
            f"| Pick using three paired draws, score on the unused fourth | {display(effects['paired_draw_selector'])} |",
            "", "These effects condition on a disagreement and weight calibration episodes using the league opponent mixture. The uncertainty resamples episodes within opponent and seed, holding the cross-fitted predictions fixed. The third rule uses additional terminal information during selection. Each score measures one move followed by the linear continuation."]


def report():
    cfg = s.data.read(OUT/"inputs.json")
    for manifest in (cfg["hashes"], s.data.read(OUT/"decision-lock.json")):
        assert all(s.league.v1.filehash(s.data.ROOT/key) == v for key,v in manifest.items())
    weights = s.data.read(s.league.OUT/"weights.json")["weights"]
    rows = []
    for fix in cfg["matrix"]:
        games = [s.data.read(s.path(fix,a)) for a in s.ARMS]
        assert all(all(g[k] == v for k,v in fix.items()) and all(g[k] == games[0][k] for k in ("lineup","opp_lineup"))
                   for g in games)
        assert all(g["arm"] == a for g,a in zip(games,s.ARMS,strict=True))
        rows.append(dict(**fix,lineup=games[0]["lineup"],opp_lineup=games[0]["opp_lineup"],
                         scores=[g["score"] for g in games],digests=[g["digest"] for g in games],
                         audits=[g["audit"] for g in games]))
    assert len(rows) == 512 and len({s.pair(r) for r in rows}) == 256
    stats = s.critic.full.primary.ev.statistics(rows,s.ARMS,weights)
    counts = {}
    for j,a in enumerate(s.ARMS):
        g = [s.data.read(s.path(r,a)) for r in cfg["matrix"]]
        tally = Counter(r["score"] for r in g)
        assert sum(tally[v] for v in (0,.5,1)) == 512
        rec = sum(mass*np.mean([r["score"] for r in g if r["op"] == op]) for op,mass in weights.items())
        np.testing.assert_allclose(stats["scores"][a],rec,atol=1e-12,rtol=0)
        counts[a] = [tally[1],tally[.5],tally[0]]
    pairs = ((s.HYBRID,s.LINEAR),(s.HYBRID,s.BASE),(s.TRUST,s.LINEAR),(s.TRUST,s.HYBRID),
             (s.TRUST,s.BASE),(s.LINEAR,s.BASE))
    s.league.write_locked(OUT/"evaluation.json",dict(**stats,counts=counts))
    cal = s.data.read(OUT/"calibration.json")
    selected = [r for r in cal if r["held_prediction"]>0.01]
    total = Counter()
    for r in rows:
        total.update(r["audits"][-1])
    md = ["# Fresh games for the gated neural critic", "",
          "Each player started from native team preview on the same 512 fixtures. The baseline uses its historical learned proposer and leaf evaluator. The independent linear chooser and frozen hybrid use the same independent proposer and the same rule for overriding search. The hybrid assigns the choice of replacement to the archived neural critic. The new player uses paired terminal outcomes to decide whether to accept a different neural replacement.", "",
          "| Policy | W–D–L | First 256 | Second 256 | Weighted score | Change vs ordinary search, points [95%] |",
          "|---|---:|---:|---:|---:|---:|"]
    for j,a in enumerate(s.ARMS):
        w,d,l = counts[a]
        diff = display(stats["paired"][a+"/"+s.BASE]) if j else "Reference"
        md.append(f"| {TITLES[a]} | {w}–{d}–{l} | {stats['panels'][0][j]:.2%} | {stats['panels'][1][j]:.2%} | {stats['scores'][a]:.2%} | {diff} |")
    md += ["","| Paired comparison | Change, points [95%] | Games improved | Games worsened |",
           "|---|---:|---:|---:|"]
    for a,b in pairs:
        e = stats["paired"][a+"/"+b]
        md.append(f"| {TITLES[a]} vs {TITLES[b]} | {display(e)} | {e['improved']} | {e['worsened']} |")
    md += ["","| Opponent | Games per policy | Weight | Ordinary | Linear | Hybrid | Trust rule |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for op,w in weights.items():
        cell = [r["scores"] for r in rows if r["op"] == op]
        md.append(f"| {op} | {len(cell)} | {w:.2%} | "+" | ".join(f"{v:.2%}" for v in np.mean(cell,axis=0))+" |")
    md += ["","## Training the decision between replacements","",
           f"From 512 fresh calibration episodes on training rosters, {len(cal)} produced a first disagreement over which replacement to play. Each supplied four paired terminal draws, yielding {len(cal)*8:,} continuations. After forcing either move, the linear policy finished both games. With both rosters excluded from the gate fit, it accepted {len(selected)} of {len(cal)} neural alternatives. The unweighted mean observed single-move gain of always using the neural alternative was {100*np.mean([r['gain'] for r in cal]):+.2f} points on those disagreements. Using the roster-excluded rule changed it to {100*sum(r['gain'] for r in selected)/len(cal):+.2f} points relative to always keeping the linear choice.", "",
           f"In full games the trust player encountered {total['trust_eligible']:,} eligible search decisions, changed the ordinary move on {total['trust_intervened']} and saw {total['trust_offered']} different neural replacements. It accepted {total['trust_accepted']} of them.", "",
           f"All 256 unordered roster pairs differ from the preceding 256-game panel. Of these, {cfg['new_pairs']} were absent from all indexed historical schedules. The 58 validation rosters and the calibration rosters are disjoint by roster contents. Each matchup has a fresh opposing-policy and model-seed assignment for that pair and a fresh battle seed. The 95% intervals resample reciprocal pairs within opponent and panel. The four checkpoint seeds are 2–5.", "",
           "[Locked protocol](protocol.md) · [Teams, submitted fours and battle seeds](teams.md) · [All scores and transcripts](evaluation.json) · [Training disagreements and paired labels](calibration.json) · [Fitted trust rule](trust.json) · [Earlier neural critic](../sketch5-mb-neural-move-critic/README.md)"]
    md[-2:-2] = decision_diagnostic(cfg["training"],cal)
    team_matrix([s.data.read(s.capture_path(r["index"])) for r in cfg["training"]],rows)
    (OUT/"README.md").write_text("\n".join(md)+"\n")
    print("\n".join(md[:19]),flush=True)


if __name__ == "__main__":
    s.data.init()
    report()

