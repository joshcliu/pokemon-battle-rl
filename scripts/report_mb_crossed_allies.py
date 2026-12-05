"""Audit complete counterfactuals, split-draw decision transfer, and the frozen league."""
from collections import defaultdict
from pathlib import Path

import numpy as np

import train_mb_crossed_allies as training

study = training.study
data = training.data


def fmt(v):
    return f"{100*v:.2f}%"


def difference(d):
    lo,hi = d["paired_95_ci"]
    return f"{100*d['weighted_delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"


def first_max(z):
    # All sets start at the incumbent, which keeps exact ties. Other ties follow saved order.
    return int(np.flatnonzero(z>=z.max()-1.e-9)[0])


def independent_draws(rows):
    estimates = []
    for row in rows:
        if not row["validation"]:continue
        ys = row["outcomes"]
        splits = [t.mean(0) for t in np.split(ys,2)]
        held = []
        for choose,score in (splits,splits[::-1]):
            additive = training.effects(choose[:,None])[0].ravel()
            a,p = first_max(additive),first_max(choose)
            held.append([score[a]-score[0],score[p]-score[0],score[p]-score[a],a!=p])
        estimates.append((row["op"],row["index"],np.mean(held,axis=0)))
    means=np.zeros(4);boot=np.zeros((10000,4));rng=np.random.default_rng(7920502)
    for op in study.league.OPPONENTS[-2:]:
        group=defaultdict(list)
        for tag,i,z in estimates:
            if tag==op:group[i].append(z)
        z=np.array([np.mean(x,axis=0) for x in group.values()])
        means+=.5*z.mean(0)
        boot+=.5*z[rng.integers(len(z),size=(len(boot),len(z)))].mean(1)
    return {key:dict(value=value,interval=np.quantile(boot[:,j],[.025,.975]).tolist())
            for j,(key,value) in enumerate(zip(("additive_vs_incumbent","free_vs_incumbent",
                    "free_vs_additive","different"),means,strict=True))}


def example(rows):
    held=sorted((r for r in rows if r["validation"]),key=lambda r:(r["index"],r["board"]["request"],r["key"]))
    def repeats(row):
        early,late=[a.mean(0).reshape(2,2) for a in np.split(row["outcomes"],2)]
        for axis in (0,1):
            a,b=[np.diff(z,axis=axis).ravel() for z in (early,late)]
            if a.prod()<0 and (a*b>0).all():return True
        return False
    r=next((r for r in held if repeats(r)),held[0])
    board=r["board"];fixture=study.root(r["index"])
    match=data.Match(independent=True)
    try:
        study.league.league_opponent(match,r["op"],r["own"],r["foe"])
        match.reset(r["own"],r["foe"],fixture["sim"],r["seat"],preview="native")
        for step in board["prefix"]:match.battle.step(step["choices"])
        assert study.replay.observation(match)==board["digest"] and match.battle.turn==board["turn"]
        active=[[mon.name if mon else "empty" for mon in side] for side in
                (match.view.active_pokemon,match.view.opponent_active_pokemon)]
    finally:match.battle.close()
    halves=np.stack([a.sum(0) for a in np.split(r["outcomes"],2)],axis=1)
    return dict(index=r["index"],turn=board["turn"],request=board["request"],key=r["key"],
        own=Path(r["own"]).stem,foe=Path(r["foe"]).stem,seat=r["seat"],seed=r["seed"],
        op=r["op"],sim=fixture["sim"],lineups=[fixture["lineup"],fixture["opponent_lineup"]],
        active=active,orders=board["orders"],win_equivalents=halves.tolist(),repeated=repeats(r))


def main():
    for k in ("roots","endings","fit","screen"):
        assert int((study.RUN/f"{k}.status").read_text())==0
    fixtures = data.read(study.OUT/"collection.json")["fixtures"]
    result = data.read(study.OUT/"verified.json")
    val = data.read(study.OUT/"validation.json")["metrics"]
    counts = data.read(study.OUT/"fit.json")
    rows = training.dataset()
    assert counts["terminal"]==len(rows)*32
    seen = [set(r[k] for r in fixtures if r["validation"]==held for k in ("own","foe"))
            for held in (False,True)]
    assert seen[0].isdisjoint(seen[1])
    bench = data.read(study.incumbent.OUT/"verified.json")["screen"]
    score = {a:v["screen"] for a,v in result["results"].items()}
    assert all(v["games"]==640 and v["seeds"]==list(data.SEEDS) for v in score.values())
    headroom = independent_draws(rows)
    shared = sum(len(r["board"]["strata"])>1 for r in rows)
    requests = sum(r["requests"] for r in fixtures)
    eligible = sum(r["eligible"] for r in fixtures)
    def tactical(orders):
        cats=np.array([[training.move_type(p) for p in s.split(",")] for s in orders])
        return dict(guard=bool(cats[:,:,1].any()),support=bool(cats[:,:,2].any()),
                    switch=bool(cats[:,:,0].any()),target=bool(cats[:,:,5:7].any()))
    tactics = {tag:{k:sum(tactical(r["board"]["orders"])[k] for r in rows if tag in r["board"]["strata"])
                    for k in ("guard","support","switch","target")} for tag in ("targeted","random")}
    replay=example(rows)
    audit = dict(draws=headroom,example=replay,training_rosters=len(seen[0]),validation_rosters=len(seen[1]),
                 eligible=eligible,requests=requests,duplicate_strata=shared,tactics=tactics)
    study.league.write_locked(study.OUT/"audit.json",audit)
    pairdiff=result["interaction_vs_additive"]
    md=["# Does counterfactual training help two allied Pokémon coordinate?","",
        f"The incumbent scored **{fmt(bench['weighted_score'])}**, the shared per-Pokémon correction scored **{fmt(score[study.ARMS[0]]['weighted_score'])}**, and the correction with a partner interaction scored **{fmt(score[study.ARMS[1]]['weighted_score'])}**. Each policy played the same 640 games from native team preview. Adding the interaction changed the weighted win rate by {difference(pairdiff)} percentage points.",
        "","| Candidate | Frozen league | Change from incumbent, points [paired 95%] |",
        "|---|---:|---:|",f"| Incumbent modal-reply planner | {fmt(bench['weighted_score'])} | Reference |"]
    names=("Shared allied correction","Shared plus partner interaction")
    for label,a in zip(names,study.ARMS,strict=True):
        md.append(f"| {label} | {fmt(score[a]['weighted_score'])} | {difference(score[a]['against_incumbent'])} |")
    md+=["","## What each Pokémon learns","",
        "From the same public board, vary each ally between two candidate commands. The shared correction learns whether changing a move increases eventual wins on average over the two partner moves. The interaction learns how much that advantage depends on the partner’s move. Both use the incumbent transformer’s frozen per-command representations and the same eight matched battle draws per four-command set. The learned value corrections affect the final joint command. All other turns retain the incumbent decision.",
        "",f"Across {len(fixtures)} preview-to-finish training-roster fixtures, {eligible:,} of {requests:,} decision requests ({fmt(eligible/requests)}) offered all four combinations in the eight-move shortlist. The two sampling rules produced {counts['fit']} distinct fitting sets and {counts['held']} validation sets. They selected the same set {shared} times. The {counts['terminal']:,} terminal games contain four commands per set and eight draws per command. Training and validation use disjoint rosters.",
        "","| Roster-disjoint branch evaluation | Unique sets | First-half preference reversals | Repeated on independent draws | Choices changed by interaction |",
        "|---|---:|---:|---:|---:|"]
    for tag in ("all","targeted","random"):
        m=val[tag]
        md.append(f"| {tag.capitalize()} | {m['boards']} | {m['first_half_reversals']} | {m['same_reversals']} | {m['changed_by_interaction']} |")
    d=headroom["free_vs_additive"];lo,hi=d["interval"]
    add=headroom["additive_vs_incumbent"];joint=headroom["free_vs_incumbent"]
    md+=["",f"When the two move selectors could learn directly on four draws of each validation position and were scored on four fresh draws, choosing a complete pair gained {100*joint['value']:+.2f} branch-win points relative to the incumbent. Choosing the two commands from their marginal values gained {100*add['value']:+.2f} points. The direct comparison was {100*d['value']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]. Both halves were used in turn. This diagnostic can use outcomes from the same board during selection. The deployed heads must generalize to unseen boards.",
        "","## One crossed battle position","",
        f"{replay['own']} fielded {' and '.join(replay['active'][0])} against {' and '.join(replay['active'][1])} on {replay['foe']} on turn {replay['turn']}. The opponent was {replay['op']}, checkpoint seed {replay['seed']}, battle seed {replay['sim']}. The first row is the incumbent move. Entries count wins with half credit for draws in each independent group of four terminal games.",
        "","| Left command | Right command | First four | Second four |","|---|---|---:|---:|"]
    for order,(early,late) in zip(replay["orders"],replay["win_equivalents"],strict=True):
        left,right=order.split(",")
        md.append(f"| {left.strip()} | {right.strip()} | {early:g}/4 | {late:g}/4 |")
    md+=["","The illustration uses the first validation fixture in index order with a strict preference reversal in the same direction in both halves." if replay["repeated"] else "No validation position reproduced a strict reversal in the same direction in both halves. The illustration uses the first validation fixture in index order.",
        "","## Opponents and teams","",
        "| Opponent | Weight | Incumbent wins | Shared wins | Shared plus interaction wins |","|---|---:|---:|---:|---:|"]
    weights=data.read(study.league.OUT/"weights.json")["weights"]
    for op,w in weights.items():
        counts_by=[v["per_opponent"][op] for v in [bench,*[score[a] for a in study.ARMS]]]
        md.append(f"| {op} | {100*w:.2f}% | "+" | ".join(f"{v['wins']}/{v['games']}" for v in counts_by)+" |")
    matrix=data.read(data.OUT/"team-matrices.json")["offsets"]["1"]
    assert len(matrix)==16
    md+=["","Both archived champions supplied training opponents. Each received 48 fitting and 20 validation fixtures. The frozen screen used 16 reciprocal matchup pairs, checkpoint seeds 2–5 and all five original opponents. The search budget was eight joint candidates, eight hypothetical worlds and three turns. A draw counts as half a win in each weighted score.",
        "","Each of these roster pairs played in both directions, with both sides selecting four using native BC preview.",
        "","| Matchup | Matchup | Matchup | Matchup |","|---|---|---|---|"]
    for i in range(0,16,4):
        md.append("| "+" | ".join(" ↔ ".join(pair) for pair in matrix[i:i+4])+" |")
    md.append("")
    for a,v in result["results"].items():
        if v["confirmation"]:md.append(f"Independent 1,280-game confirmation for {a} scored {fmt(v['confirmation']['weighted_score'])}.")
    if not any(v["confirmation"] for v in result["results"].values()):
        md.append("Both scores fell below the 70% development threshold for opening the separate 1,280-game confirmation.")
    allocation=study.OUT/"allocation.json"
    if allocation.exists():
        a=data.read(allocation);d=a["more_minus_fewer"][study.ARMS[1]];lo,hi=d["fixture_95"]
        md+=["","## How to spend the simulation budget","",
            f"With {a['budget_per_allocation']:,} terminal games per condition, we compared 87 fitting positions with eight draws per move against 174 positions with four draws per move. Across eight retrospective allocations the wider position sample changed held-out branch-win probability for the partner head by {100*d['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]. The interval resamples validation matchups conditional on these allocations. [Budget comparison and assignments](allocation.json)"]
    replies=study.OUT/"reply-options.json"
    if replies.exists():
        q=data.read(replies)
        ranks=dict(zip(q["ranks"],q["weighted_actual"],strict=True))
        md+=["","## Which opposing moves could a joint critic train against?","",
            f"On {q['decisions']} earlier public-response validation decisions, the opponent’s actual order was the most probable pair {fmt(ranks[1])} of the time. It appeared among the first two pairs {fmt(ranks[2])} of the time and among the first three {fmt(ranks[3])}. Each probability averages over the eight public hypothetical worlds. These are opponent predictions on a separate decision bank. A next experiment could cross two of our candidate pairs with the two leading opposing replies, measure all four terminal outcomes, and train the actor on wins conditional on the opposing reply. [Exact top-k coverage by opponent](reply-options.json)"]
    two=data.ROOT/"results/sketch5-mb-two-reply-planning/selection.json"
    if two.exists():
        trial=data.read(two)
        md+=["",f"Simply dividing the same search budget between the top two replies changed full-game validation score from {fmt(trial['control'])} to {fmt(trial['candidate'])} on fresh seeds. This comparison kept the incumbent value function. [Matched games and selection decision](../sketch5-mb-two-reply-planning/README.md)"]
    md+=["","[Prespecified protocol](protocol.md) · [Exact training, validation, seats and starting fours](collection.json) · [Eligible actions and branch outcomes on validation](validation.json) · [Frozen league team matrix and fours](../sketch5-mb-contextual-reply-learning/team-matrices.json) · [Full-game scores and paired intervals](verified.json) · [Independent-draw diagnostics](audit.json)"]
    (study.OUT/"README.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":main()

