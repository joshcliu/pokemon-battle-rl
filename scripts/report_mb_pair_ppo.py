"""Summarize the paired league screen, tactical continuations, and exact team matrices."""
import argparse
import json
from collections import Counter
from pathlib import Path

import mb_benchmark_league as league
from mb_pair_policy import ARMS,BLOCK,OUT,RUN,SEEDS,checkpoint
from mb_rollout_branches import SPEC

def read(path):
    return json.loads(path.read_text())

def pct(number):
    return f"{number*100:.1f}%"

def delta(number):
    return f"{number*100:+.1f}"

def band(bounds):
    return " to ".join(delta(x) for x in bounds)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--steps",required=True,type=int,choices=(16384,65536))
    last=ap.parse_args().steps
    schedule=[16384,65536] if last==65536 else [16384]
    locked=read(league.OUT/"protocol.json")
    weights=read(league.OUT/"weights.json")["weights"]
    parent={m:read(league.OUT/f"scores/round2-{m}-screen-2-3-4-5.json") for m in ("actor","heuristic")}
    def ids(key):return [Path(x).stem for x in locked[key]]
    team_a,team_b=ids("team_a"),ids("team_b")
    matrices=dict(training_source_a=[Path(x).stem for x in SPEC["own_train"]],
                  training_source_b=[Path(x).stem for x in SPEC["foe_train"]],
                  screen=[(a,team_b[(i+1)%16]) for i,a in enumerate(team_a)],
                  probe=[(a,team_b[(i+5)%16]) for i,a in enumerate(team_a)],observed_training={})
    run=[]
    for arm in ARMS:
        for s in SEEDS:
            counts=Counter()
            for u in range(1,last//BLOCK+1):
                info=read(OUT/"training"/f"{arm}-{s}-{u}.json")
                counts.update((f["own"],f["foe"]) for f in info["fixtures"])
            matrices["observed_training"][f"{arm}-{s}"]=[[a,b,c] for (a,b),c in sorted(counts.items())]
            run.append(dict(arm=arm,seed=s,trainable=info["trainable"],steps=info["steps"],
                            checkpoint=str(checkpoint(s,arm,last//BLOCK).relative_to(league.ROOT)),
                            sha256=league.v1.filehash(checkpoint(s,arm,last//BLOCK))))
    league.v1.save(OUT/"team-matrices.json",matrices)
    league.v1.save(OUT/"checkpoints.json",run)
    stages=["train16","eval16","tactics","probe16","driver"]
    if last==65536:stages+=["train65","eval65","probe65"]
    rc={s:int((RUN/f"{s}.status").read_text()) for s in stages}
    assert all(x==0 for x in rc.values())
    fallbacks=RUN/"unscorable-forecasts.log"
    by_script=Counter(x.split()[0] for x in fallbacks.read_text().splitlines()) if fallbacks.exists() else {}
    league.v1.save(OUT/"verification.json",dict(exit_status=rc,logged_forecast_fallbacks_including_retries=by_script))
    lines=["# Jointly training a doubles battle policy and a command-pair scorer","",
           "Both challengers start from Carol’s matching round-2 checkpoint. PPO trains the last actor and critic transformer blocks, the four expert output layers and the base action and value heads. The treatment also trains a rank-24 command-pair interaction conditioned on the policy’s command marginals. The two arms start with identical action probabilities. Both use native BC preview, terminal win/draw/loss, and the same initial rollout batch for each seed. The training league is sampled approximately uniformly by decisions and the loss is weighted to the benchmark mixture. [Locked protocol](protocol.md)","",
           f"The control has {run[0]['trainable']:,} trainable parameters. The pair treatment has {run[-1]['trainable']:,}. Full checkpoint hashes and paths on Sketch5 are in [checkpoints.json](checkpoints.json).","",
           "## Development league","",
           "Each score covers 640 full games from preview across 16 roster pairs, both directions, five frozen opponents and four seeds. Draws receive half credit. Percentage-point differences use the same battle seeds, sides and lineups. The paired intervals resample 16 roster pairs 20,000 times, conditional on these four checkpoint seeds. The fixed search uses eight candidates, eight sampled worlds and a three-turn lookahead.","",
           "| Training | Deployment | Weighted score | Difference vs parent (pp) | Paired 95% interval (pp) |",
           "|---|---|---:|---:|---:|"]
    for mode in parent:
        lines.append(f"| Round 2 | {mode} | {pct(parent[mode]['weighted_score'])} | — | — |")
    reports={}
    for steps in schedule:
        r=reports[steps]=read(OUT/f"screen-{steps}.json")
        assert len(r["scores"])==4
        for name,row in r["scores"].items():
            diff=r["versus_parent"][name]
            arm,mode=name.split("-")[-2:]
            assert row["games"]==diff["games"]==640
            lines.append(f"| {arm}, {steps:,} | {mode} | {pct(row['weighted_score'])} | {delta(diff['weighted_delta'])} | {band(diff['paired_95_ci'])} |")
    final=reports[last]
    best=max(final["scores"].values(),key=lambda row:row["weighted_score"])
    test=final["pair_versus_control"]["heuristic"]
    lo,hi=test["paired_95_ci"]
    summary=(f"The highest observed score at {last:,} decisions was {pct(best['weighted_score'])} "
             f"with {best['label'].split('-')[-2]} and {best['label'].split('-')[-1]} deployment. "
             f"Under fixed search, adding the pair scorer changed the score by {delta(test['weighted_delta'])} percentage points "
             f"relative to training the same transformer and existing heads alone (paired 95% interval {band(test['paired_95_ci'])}). ")
    if lo<=0<=hi:summary+="The interval includes zero, so this screen leaves the advantage of the added head unresolved."
    elif lo>0:summary+="The interval favors the added head on these development matchups."
    else:summary+="The interval favors the control on these development matchups."
    lines[2:2]=[summary,""]
    lines.extend(["","### Added effect of learning pair scores","",
        "| Decisions | Deployment | Pair minus control (pp) | Paired 95% interval (pp) | By seed 2, 3, 4, 5 (pp) |",
        "|---:|---|---:|---:|---|"])
    for steps,r in reports.items():
        for mode,d in r["pair_versus_control"].items():
            seeds=", ".join(delta(d["per_seed"][str(s)]) for s in SEEDS)
            lines.append(f"| {steps:,} | {mode} | {delta(d['weighted_delta'])} | {band(d['paired_95_ci'])} | {seeds} |")
    qualified=reports[16384]["passed"]
    decision=("The qualifying 16k cells were "+", ".join(qualified)+". Both arms continued from their 16k checkpoints.") if qualified else "No 16k cell passed the prespecified continuation rule, so the run ended at 16,384 decisions."
    lines.extend(["",decision,"","### Opponents at the last milestone","",
        "| Opponent | Weight | Parent actor | Control actor | Pair actor | Parent search | Control search | Pair search |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for op in league.OPPONENTS:
        x=[op,pct(weights[op])]
        for mode in ("actor","heuristic"):
            x.append(pct(parent[mode]["per_opponent"][op]["score"]))
            x.extend(pct(reports[last]["scores"][f"pairppo-{last}-{arm}-{mode}"]["per_opponent"][op]["score"]) for arm in ARMS)
        lines.append("| "+" | ".join(x)+" |")
    lines.extend(["","### Tactical decisions on separate matchups","",
      "For each eligible parent position, two plausible joint orders differ in target or tactical command. Both receive four matched continuations to terminal outcome with the parent playing subsequent moves. Each draw shares the simulator seed and continuation RNG seeds across the two orders. The shortlist exactly reproduces the archived planner at the parent. These outcome estimates can be noisy.","",
      "| Decisions | Eligible / scheduled | Strict winners | Parent top 8 | Control top 8 | Pair top 8 | Alternative better | Top 8 for better alternatives, parent / control / pair |",
      "|---:|---:|---:|---:|---:|---:|---:|---|"])
    for steps in schedule:
        probe=read(OUT/f"tactics-{steps}.json")
        h=probe["top8_hits"];alt=probe["alternative_top8"]
        lines.append(f"| {steps:,} | {probe['eligible']}/{probe['scheduled']} | {probe['strict']} | {h['parent']} | {h['control']} | {h['pair']} | {probe['alternative_winners']} | {alt['parent']} / {alt['control']} / {alt['pair']} |")
    eligible=[r for r in probe["rows"] if "terminal" in r]
    if eligible:
        shortlist=sum(r["head_changed_shortlist"] for r in eligible)
        greedy=sum(r["head_changed_greedy"] for r in eligible)
        lines.extend(["",f"At {last:,} decisions, disabling just the pair residual at inference changed the greedy order on {greedy}/{len(eligible)} probe positions and the membership of the planner shortlist on {shortlist}/{len(eligible)}. This within-checkpoint diagnostic measures whether the learned head affects decisions."])
    lines.extend(["","### Team matrix","",
       "Both sides use native BC preview to pick four from six. Every development pair plays in both directions against every opponent. Probe matchups use different simulator seeds. The final 16 teams remain reserved. The machine-readable matrix lists the training source pools and counts every actual ordered training pair by arm and seed. [Exact training and evaluation team matrices](team-matrices.json)","",
       "| Team A | League opponent roster | Probe opponent roster |","|---|---|---|"])
    for (a,b),(_,c) in zip(matrices["screen"],matrices["probe"],strict=True):
        lines.append(f"| {a} | {b} | {c} |")
    lines.extend(["","### Reproduction","",
        "Training resumed from its checkpoints after the frozen BC-reply opponent encountered a fainted Magikarp placeholder in simulated continuations. The adapter handles empty targets and fainted roster entries. If the forecast still invents an unidentifiable actor, it invokes the existing planner fallback to the policy prior for that one decision. Both arms use this adapter. Previously completed simulations and updates were retained. The initial manifest is archived in [inputs-before-forecast-repair.json](inputs-before-forecast-repair.json).","",
        "Use the environment export from `runs/sketch5-mb-gap-ppo/launch.sh`. Training, frozen-league evaluation, and the independent probe use `scripts/train_mb_pair_ppo.py`, `scripts/eval_mb_pair_ppo.py`, and `scripts/tactical_mb_pair_ppo.py`. The continuation criterion and stage sequence are in `scripts/run_mb_pair_screen.sh`. Detailed score files include per-seed and per-opponent deltas. Each tactical file includes the two orders and all eight terminal outcomes for each eligible position."])
    lines.extend(["",f"All completed stages exited successfully. The forecast fallback log, including retries, recorded {by_script.get('scripts/train_mb_pair_ppo.py',0)} training calls and {by_script.get('scripts/eval_mb_pair_ppo.py',0)} league evaluation calls. [Verification](verification.json)"])
    (OUT/"README.md").write_text("\n".join(lines)+"\n")

if __name__=="__main__":main()

