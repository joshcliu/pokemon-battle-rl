"""Produce the study report, provenance and exact fixture matrices on Sketch5."""
import json
from statistics import median
from collections import Counter
from pathlib import Path

import mb_benchmark_league as league
from eval_mb_pair_outcomes import MODES,label
from mb_pair_outcome_data import OUT,RUN,TOTAL,TRAIN,DRAWS,read
from mb_pair_policy import SEEDS
from mb_pair_policy import move_table
from mb_rollout_branches import SPEC
from train_mb_pair_outcomes import ARMS,UPDATES,checkpoint

def get(file):
    return json.loads(file.read_text())

def pct(x):
    return f"{100*x:.1f}%"

def pp(x):
    return f"{100*x:+.2f}"

def ci(row):
    return " to ".join(pp(x) for x in row["paired_95_ci"])

def desc(rows):
    return [{"own":a,"opponent":b,"games_started":count} for (a,b),count in sorted(rows.items())]

def main():
    phases={s:int((RUN/f"{s}.status").read_text()) for s in ("branches","training","eval","diagnostics","interactions","interaction_scores","learning")}
    assert all(v==0 for v in phases.values())
    league_run=get(OUT/"screen.json")
    scores,diffs=league_run["scores"],league_run["comparisons"]
    matrix=get(league.OUT/"protocol.json")
    pairs=[(Path(a).stem,Path(matrix["team_b"][(i+1)%16]).stem) for i,a in enumerate(matrix["team_a"])]
    arms={"Round 2":lambda m:"round2-"+m,"Original pair PPO":lambda m:"pairppo-16384-pair-"+m,
          "Higher-rate PPO":lambda m:label("rate",m),"Higher-rate PPO + paired outcomes":lambda m:label("paired",m)}
    runs={};rosters={}
    for arm in ARMS:
        for seed in SEEDS:
            freq=Counter()
            for u in range(1,UPDATES+1):
                row=get(OUT/"training"/f"{arm}-{seed}-{u}.json")
                freq.update((f["own"],f["foe"]) for f in row["fixtures"])
            rosters[f"{arm}-{seed}"]=desc(freq)
            ck=checkpoint(seed,arm,UPDATES)
            runs[f"{arm}-{seed}"]={"path":str(ck.relative_to(league.ROOT)),"sha256":league.v1.filehash(ck)}
    extra=[read(i) for i in range(TOTAL)]
    flags=[{"index":r["index"],"own":r["own"],"opponent":r["foe"],"seat":r["seat"],
            "policy":r["opponent"],"seed":r["seed"],"sim":r["sim"],"lineup":r["lineup"],
            "opp_lineup":r["opp_lineup"],"eligible":"choices" in r} for r in extra]
    league.v1.save(OUT/"team-matrices.json",dict(screen=pairs,both_directions=True,
                    train_a=[Path(p).stem for p in SPEC["own_train"]],train_b=[Path(p).stem for p in SPEC["foe_train"]],
                    on_policy=rosters,training_branches=flags[:TRAIN],diagnostic_branches=flags[TRAIN:]))
    assert len(scores)==8 and all(r["games"]==640 for r in scores.values())
    scripts=["mb_pair_outcome_data.py","train_mb_pair_outcomes.py","eval_mb_pair_outcomes.py","report_mb_pair_outcomes.py","probe_mb_pair_interactions.py","learning_mb_pair_outcomes.py"]
    league.v1.save(OUT/"verification.json",dict(stages=phases,checkpoints=runs,new_league_games=2560,
          scripts={s:league.v1.filehash(league.ROOT/"scripts"/s) for s in scripts}))
    diags={split:get(OUT/f"diagnostic-{split}.json") for split in ("training","fresh","previous_probe")}
    def compare(left,right):
        return diffs[f"{left}--{right}"]
    primary=compare(label("rate","heuristic"),label("paired","heuristic"))
    parent=compare("round2-heuristic",label("paired","heuristic"))
    best=scores[label("paired","heuristic")]["weighted_score"]
    lines=["# Joint PPO with matched terminal feedback","",
       f"The auxiliary-loss challenger scored {pct(best)} with search. Adding paired outcomes changed the score by {pp(primary['weighted_delta'])} percentage points versus the identical higher-rate PPO control (paired 95% interval {ci(primary)}). Against Carol’s round 2 the difference was {pp(parent['weighted_delta'])} points ({ci(parent)}).","",
       "Both models train the final actor and critic transformer blocks, output layers, four expert outputs and rank-24 pair head together. The head’s learning rate increases tenfold in both arms. PPO receives the terminal win/draw/loss. The treatment additionally learns from two legal joint orders at the same board with one partner’s choice held fixed. A draw in which one order scores better supplies a pairwise logistic training target. The auxiliary gradient goes directly to the pair head. The subsequent plays use the frozen round-2 policy with matched RNG. [Locked protocol](protocol.md)","",
       "The credit-assignment design draws on the idea of varying one action while holding the partner fixed. Here the target is a difference in terminal results from paired simulations. [Foerster et al., Counterfactual Multi-Agent Policy Gradients](https://arxiv.org/abs/1705.08926)","",
       "## Full games from preview","",
       "| Model | Actor only | Fixed three-turn search |","|---|---:|---:|"]
    for name,fn in arms.items():
        lines.append("| "+name+" | "+" | ".join(pct(scores[fn(m)]["weighted_score"]) for m in MODES)+" |")
    lines+=["","Each cell covers 640 games on 16 roster pairs in both directions, five opponents and seeds 2–5. Scores use the frozen league weights and half credit for draws. The 95% intervals resample the 16 roster pairs 20,000 times and are conditional on these checkpoint seeds.","",
            "| Comparison | Deployment | Change (pp) | Paired 95% interval | By seed 2, 3, 4, 5 (pp) |","|---|---|---:|---:|---|"]
    for m in MODES:
        for name,a,b in [("Paired feedback vs higher-rate control",label("rate",m),label("paired",m)),
                         ("Higher rate vs original rate","pairppo-16384-pair-"+m,label("rate",m)),
                         ("Paired feedback vs round 2","round2-"+m,label("paired",m))]:
            d=compare(a,b);s=", ".join(pp(d["per_seed"][str(k)]) for k in SEEDS)
            lines.append(f"| {name} | {m} | {pp(d['weighted_delta'])} | {ci(d)} | {s} |")
    lines+=["","| Opponent with fixed search | Weight | Round 2 | Original pair PPO | Higher-rate PPO | With paired feedback |",
            "|---|---:|---:|---:|---:|---:|"]
    weights=get(league.OUT/"weights.json")["weights"]
    for op in league.OPPONENTS:
        vals=[pct(scores[fn("heuristic")]["per_opponent"][op]["score"]) for fn in arms.values()]
        lines.append("| "+" | ".join([op,pct(weights[op]),*vals])+" |")
    lines+=["","## Did the head learn which command to change?","",
       "A strict winner has the higher average terminal result over four matched draws. Ordering accuracy measures which of the two tested commands the model prefers. Top-eight coverage measures whether search can consider that winner. Head-on/off counts compare each model with its own residual disabled.","",
       "| Fixture set | Model | Correct ordering / strict | Better alternative preferred / alternative wins | Winner in top 8 / strict | First pick changed / eligible | Shortlist changed / eligible | Median absolute change in logit margin |",
       "|---|---|---:|---:|---:|---:|---:|---:|"]
    for split,d in diags.items():
        for arm,stats in d["summary"].items():
            lines.append(f"| {split} | {arm} | {stats['correct']}/{d['strict']} | {stats['alternative_correct']}/{d['alternative_better']} | {stats['top8']}/{d['strict']} | {stats['head_greedy']}/{d['eligible']} | {stats['head_shortlist']}/{d['eligible']} | {stats['median_abs_margin_change']:.3f} |")
    lines+=["","| PPO decisions | Model | Training pair order correct | Fresh pair order correct | Fresh first choices changed by the head |",
            "|---:|---|---:|---:|---:|"]
    for steps,row in sorted(get(OUT/"learning.json").items(),key=lambda x:int(x[0])):
        for arm in ARMS:
            tr,fr=row["training"],row["fresh"]
            lines.append(f"| {steps} | {arm} | {tr['models'][arm]['correct']}/{tr['strict']} | {fr['models'][arm]['correct']}/{fr['strict']} | {fr['models'][arm]['head_greedy']}/{fr['eligible']} |")
    d=diags["training"]; h=diags["fresh"]
    lines+=["","| Positions where the alternative scored better | Residual moved toward the winner | Median preference for the original command before the residual (logits) | Median residual change in that preference |",
            "|---|---:|---:|---:|"]
    for split,diagnostic in diags.items():
        group=[r["arms"]["paired"] for r in diagnostic["rows"] if r["winner"]==1]
        shifts=[v["advantage"]-v["base_margin"] for v in group]
        lines.append(f"| {split} | {sum(x<0 for x in shifts)}/{len(shifts)} | {median(v['base_margin'] for v in group):.2f} | {median(shifts):+.2f} |")
    lines+=["",f"The training bank contained {d['eligible']} eligible positions from {TRAIN} attempts and {d['eligible']*DRAWS*2:,} terminal continuations. The fresh ranking diagnostic used {h['eligible']} positions from {TOTAL-TRAIN} attempts and {h['eligible']*DRAWS*2:,} continuations. The older 80-position development probe uses separate teams from the auxiliary bank. PPO used 16,384 on-policy decisions per arm and seed in addition to this branch budget. The terminal labels describe both first actions under the parent continuation policy in a shared hidden simulator world.","",
       "## Team matrix","",
       "Both teams use BC preview to select four Pokémon from six. Every screen row is played in both directions with all five opponents. The final 16-team reserve remains available. [Exact team matrix for PPO, paired branches and evaluation](team-matrices.json)","",
       "| Team A | Team B |","|---|---|"]
    lines.extend(f"| {a} | {b} |" for a,b in pairs)
    factorial=get(OUT/"interactions.json")
    lines+=["","## Does the best move depend on the partner’s command?","",
       f"Across {factorial['eligible']} legal four-command comparisons, both conditional preferences had strict empirical winners in {factorial['both_strict']} positions. The winning focal move reversed when the partner changed commands in {factorial['crossover']} of those positions. The four cells have four continuations each. The interaction sign compares the two conditional margins, including positions with a tied conditional preference. [Supplementary protocol](interaction-probe.md) · [All four-command outcomes](interactions.json)","",
       "| Model | Both preferences correct on strict cases | Both correct on reversals | Correct interaction sign on nonzero cases |",
       "|---|---:|---:|---:|"]
    for arm,s in factorial["scores"].items():
        lines.append(f"| {arm} | {s['both_strict_correct']}/{factorial['both_strict']} | {s['crossover_correct']}/{factorial['crossover']} | {s['interaction_correct']}/{factorial['interaction_nonzero']} |")
    moves={v:k for k,v in move_table().items()}
    for case in factorial["rows"]:
        if not case["crossover"]:continue
        r=extra[case["index"]]
        lines+=["",f"One observed reversal occurred on turn {r['turn']} with {r['own']} against {r['foe']}. Each row uses the same four continuation draws.","",
                "| Left command | Right command | Wins | Draws | Losses |","|---|---|---:|---:|---:|"]
        for acts,outcomes in zip(case["actions"],case["outcomes"],strict=True):
            names=[]
            for slot,code in enumerate(acts):
                if code==0:names.append("Pass")
                elif code<=6:names.append(f"Switch {code}")
                else:
                    target=(code-7)%5-2
                    names.append(moves[r["semantic"][slot,code]]+(f" ({target:+})" if target else ""))
            lines.append(f"| {names[0]} | {names[1]} | {outcomes.count(1)} | {outcomes.count(0)} | {outcomes.count(-1)} |")
        break
    lines+=["","## Interpretation","",
       "Keep Carol’s round-2 model as the incumbent. Increasing the pair head’s learning rate and adding terminal comparisons made it change first choices and search shortlists. Its adjustments toward winning alternatives transferred poorly to new positions, and its standalone score fell below the parent. The searched league difference between the two higher-rate arms is small relative to its paired interval.","",
       "A controlled follow-up would train the pair head on four legal orders from each training position. Estimate how much switching the focal move changes win probability under each of two partner moves, and learn the difference between those effects. Pairwise and four-way training should receive the same simulator budget, transformer, PPO settings, native preview and evaluation. Measure both preferences on fresh, independently repeated reversals and retain the full-game league score as the primary endpoint. The four observed reversals motivate this test, with substantial sampling uncertainty from four draws per cell.","",
       "[Score and confidence interval data](screen.json) · [Fresh diagnostic outcomes](diagnostic-fresh.json) · [Stage statuses and checkpoint hashes](verification.json)"]
    (OUT/"README.md").write_text("\n".join(lines)+"\n")

if __name__=="__main__":main()

