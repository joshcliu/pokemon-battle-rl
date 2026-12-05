"""Verify paired full battles and summarize what real changes in both moves bought."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

import eval_mb_contextual_replies as ev
import report_mb_benchmark_league as report

data = ev.data
league = ev.league
ARMS = ev.train.ARMS
DISPLAY = {"learnedreply": "Learned opponent replies", "returngatedreply": "Learned replies with terminal-return gate"}
CONTEXT = "Contextual scorer with original opponent replies"


def percent(x):
    return f"{100*x:.2f}%"


def points(x):
    return f"{100*x:+.2f}"


def difference(comp):
    lo, hi = comp["paired_95_ci"]
    return f"{points(comp['weighted_delta'])} [{points(lo)}, {points(hi)}]"


def interaction(fixtures):
    records = []
    for r in fixtures:
        if not r.get("rectangle") or not r["validation"] or r["shared"]:
            continue
        y = np.asarray(r["outcomes"])
        # Columns are (a,b), (c,d), (a,d), (c,b). Decisions are scored on unseen draws.
        scores = []
        for use in combinations(range(len(y)), len(y)//2):
            rest = sorted(set(range(len(y))) - set(use))
            a, b, c, d = y[list(use)].mean(0)
            contrast = (a+b-c-d)/4
            pooled = np.array([a-contrast, b-contrast, c+contrast, d+contrast])
            choices = [int(np.argmax(y[list(use)].mean(0))), int(np.argmax(pooled))]
            v = y[rest].mean(0)
            scores.append([v[choices[0]]-v[0], v[choices[1]]-v[0], v[choices[0]]-v[choices[1]]])
        records.append(dict(index=r["index"], opponent=r["op"], route=r["route"], orders=r["orders"],
            outcomes=y.sum(0).tolist(), draws=len(y), comparison=np.mean(scores,axis=0).tolist()))
    if not records:
        return dict(boards=[], estimates=[], pair_count=0)
    grouped=defaultdict(list)
    for r in records: grouped[r["opponent"], r["index"]].append(r["comparison"])
    weights = data.read(league.OUT/"weights.json")["weights"]
    available = sum(w for op,w in weights.items() if any(o==op for o,i in grouped))
    est=np.zeros(3); boot=np.zeros((20000,3)); rng=np.random.default_rng(619270)
    for op,w in weights.items():
        vals=[np.mean(group,axis=0) for (o,i),group in grouped.items() if o==op]
        if not vals:continue
        x=np.asarray(vals); weight=w/available
        est+=weight*x.mean(0);boot+=weight*x[rng.integers(0,len(x),(len(boot),len(x)))].mean(1)
    return dict(boards=records, pair_count=len(grouped), represented_weight=available,
        estimates=[dict(label=key,mean=float(est[i]),paired_95=np.quantile(boot[:,i],[.025,.975]).tolist())
            for i,key in enumerate(("joint_minus_original","additive_minus_original","joint_minus_additive"))])


def main():
    results={arm:data.read(data.OUT/f"verified-{arm}.json") for arm in ARMS}
    for arm, item in results.items():
        for s in data.SEEDS: ev.version(arm,s)
        assert item["screen"]["games"]==640
        assert (item["independent_confirmation"] is not None)==(item["screen"]["weighted_score"]>=.7)
    baseline=report.score(ev.CONTEXT,"screen",list(data.SEEDS))
    comparison=ev.evaluation.compare(ev.evaluation.label(ARMS[0]),ev.evaluation.label(ARMS[1]),"screen",list(data.SEEDS))
    source=data.read(data.OUT/"data.json")
    validate=[data.read(data.OUT/f"prediction-{s}.json")["comparison"] for s in data.SEEDS]
    assert len(source["fixtures"])==640 and all(v["learned"]["n"]==validate[0]["original"]["n"] for v in validate)
    parity=data.read(data.OUT/"deployment-parity.json")["boards"]
    assert len(parity)==8 and {x["seat"] for x in parity}=={"p1","p2"}
    gates=data.read(ev.gate.GATE/"data.json")
    branches=data.read(ev.gate.GATE/"validation.json")
    inter=interaction(gates["fixtures"])
    status={stage:int((data.RUN/(stage+".status")).read_text()) for stage in
            ("smoke-v2","collect-v2","fit-v2","gate-roots","gate-endings","gate-fit","parity",*["score-"+a for a in ARMS])}
    assert not any(status.values())
    frozen=data.read(league.OUT/"protocol.json")
    team_matrix={str(d):[[Path(a).stem,Path(frozen["team_b"][(i+d)%16]).stem] for i,a in enumerate(frozen["team_a"])] for d in (1,5,9)}
    dev_rows=report.read_rows(ev.CONTEXT,"screen",list(data.SEEDS))
    matrix=dict(seeds=list(data.SEEDS),offsets=team_matrix,screen=1,confirmation=[5,9],
        weights=data.read(league.OUT/"weights.json")["weights"],full_screen_games=[{k:r[k] for k in
        ("seed","sim","shift","pair","direction","opponent","own","foe","seat","lineup","opp_lineup")} for r in dev_rows],
        response_training=source["fixtures"],return_training=[{k:r[k] for k in
        ("index","sim","own","foe","seat","op","seed","route","validation","lineup","opponent_lineup")} for r in gates["fixtures"]])
    league.v1.save(data.OUT/"team-matrices.json",matrix)
    league.v1.save(data.OUT/"verified.json",dict(status=status,screen={a:r["screen"] for a,r in results.items()},baseline=baseline,
        confirmations={a:r["independent_confirmation"] for a,r in results.items()},gated_minus_learned=comparison,
        validation=branches["metrics"],rectangle_test=inter))
    summary=["# Learning opponent replies for joint doubles search","",
        "Each policy plays a full game from native team preview. The same contextual transformer proposes eight joint commands, tests eight public worlds for three turns, and uses the same leaf value. The first challenger fits the opposing move pair seen in those positions. The second learns from terminal game outcomes when to use that forecast.",
        "","| Policy | Weighted score | Difference from original replies, points [paired 95%] |",
        "|---|---:|---:|",f"| {CONTEXT} | {percent(baseline['weighted_score'])} | Reference |"]
    for a,r in results.items():
        s=r["screen"];summary.append(f"| {DISPLAY[a]} | {percent(s['weighted_score'])} | {difference(s['against_context'])} |")
    summary += ["",f"The gate changed the score by {difference(comparison)} points relative to using learned replies on every searchable decision. The interval resamples the 16 reciprocal team matchups and is conditional on training seeds 2–5. Each arm played the same 640 games against five opponents.",
        "", "| Opponent | Weight | Original replies | Learned replies | With gate |","|---|---:|---:|---:|---:|"]
    for op,w in matrix["weights"].items():
        parts=[baseline["per_opponent"][op]["score"]]+[results[a]["screen"]["per_opponent"][op]["score"] for a in ARMS]
        summary.append(f"| {op} | {percent(w)} | "+" | ".join(map(percent,parts))+" |")
    summary+=["","## Did the model learn opposing move pairs?","",
        f"The 640 collection games yielded {source['positions']:,} observed simultaneous responses. The split used 256 distinct fitting matchups and 64 matchups using a disjoint roster pool, with two games per matchup. On the {validate[0]['original']['n']:,} held-out decisions, {validate[0]['original']['supported']:,} observed pairs were available in at least one of the eight modeled worlds.",
        "","| Held-out predictor | Weighted exact-pair accuracy, all positions | Joint log loss, supported positions |",
        "|---|---:|---:|"]
    for key,title in (("original","Original BC"),("learned","Fitted reply model")):
        summary.append(f"| {title} | {percent(np.mean([p[key]['weighted_top1'] for p in validate]))} | {np.mean([p[key]['weighted_nll'] for p in validate]):.3f} |")
    v=branches["metrics"]["validation"]
    summary+=["","## When did changing the joint move help?","",
        f"The two policies generated {len(gates['fixtures'])} fresh full-game trajectories. On {gates['rows']} trajectories we found a disagreement and measured each alternative under six matched terminal draws. This used {gates['new_terminal_games']:,} distinct terminal continuations. The validation set covered 32 held-out matchups before requiring a disagreement. The mean change on selected validation disagreements was {points(v['all_disagreements']['estimate'])} win points for always taking the new move and {points(v['gated']['estimate'])} for the gate. These estimates condition on reaching a disagreement and continuing with the original contextual search.",
        ""]
    if inter["estimates"]:
        e=inter["estimates"][-1]; lo,hi=e["paired_95"]
        summary.append(f"On {len(inter['boards'])} unique held-out boards from {inter['pair_count']} matchups, both Pokémon changed moves and both crossed combinations were legal. Selecting among all four moves on three matched draws and scoring on the other three gave the joint ranking {points(e['mean'])} win points relative to fitting separate move values [{points(lo)}, {points(hi)}]. Each team matchup contributes once within opponent.")
    else:summary.append("No eligible held-out disagreement had all four crossed orders.")
    for a,r in results.items():
        if r["independent_confirmation"]:
            summary+=["",f"{DISPLAY[a]} scored {percent(r['independent_confirmation']['weighted_score'])} on the separate 1,280-game confirmation."]
    if all(r["independent_confirmation"] is None for r in results.values()):
        summary+=["","Neither arm reached the 70% development threshold for the 1,280-game confirmation."]
    summary+=["","[Exact teams, four-Pokémon lineups, opponents and seeds](team-matrices.json) · [Verified scores and branch estimates](verified.json) · [Locked protocol](protocol.md)"]
    (data.OUT/"README.md").write_text("\n".join(summary)+"\n")
    print("\n".join(summary),flush=True)


if __name__=="__main__":
    main()

