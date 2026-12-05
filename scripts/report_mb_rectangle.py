"""Write the completed cost-matched joint PPO comparison and check all checkpoint identities."""
import json
from pathlib import Path
import numpy as np
import mb_benchmark_league as league
import mb_rectangle_ppo as fit
from eval_mb_seventy import OUT
from report_mb_benchmark_league import read_rows

def read(p):return json.loads(p.read_text())
def pct(x):return f"{x*100:.1f}%"
def delta(c):
    lo,hi=c["paired_95_ci"]
    return f"{100*c['weighted_delta']:+.2f} pp ({100*lo:+.2f} to {100*hi:+.2f})"

def main():
    root=fit.OUT
    d={a:read(OUT/f"{a}-screen.json") for a in fit.ARMS}
    comp=read(OUT/"four-vs-two-screen.json")
    ranking=read(root/"coordination-8.json")
    staged={key:int((fit.RUN/f"{key}.status").read_text()) for key in ("branches","training","repeat","diagnostics","credit8","credit16","eval")}
    assert all(s==0 for s in staged.values())
    hashes={}
    team_pairs=set()
    for arm in fit.ARMS:
        version=read(OUT/"versions"/f"{arm}.json")
        for source,digest in version.items():
            assert league.v1.filehash(league.ROOT/source)==digest
        hashes[arm]=version
        for mode in ("actor","heuristic"):
            label=f"mb70-{arm}-{mode}"
            games=read_rows(label,"screen",list(league.SEEDS))
            assert len(games)==640
            team_pairs.update(tuple(sorted((g["own"],g["foe"]))) for g in games)
            score=d[arm][mode]
            assert len(score["per_opponent"])==5 and set(score["per_seed"])==set(map(str,league.SEEDS))
    assert len(team_pairs)==16
    league.v1.save(root/"verification.json",dict(stages=staged,versioned_files=hashes,paired_games_per_score=640,team_pairs=sorted(team_pairs)))
    text=["# Does learning both partners’ choices improve full-game play?","",
          f"Four-command feedback changed the searched score by **{delta(comp['heuristic'])}** relative to the matched two-command control. Each training arm uses 473 shared boards, 3,784 terminal outcomes and 16,384 on-policy PPO decisions per seed. Both update the final actor and critic transformer blocks, output heads and rank-24 interaction. The extra simulation-based loss updates the pair scorer. The four-command arm spends two draws on each cell and includes an interaction regression term. The two-command control spends four draws on each of two moves with the partner fixed.","",
          "| Policy | Actor | With fixed three-turn search | Searched difference vs Carol’s round 2 (paired 95% interval) |","|---|---:|---:|---:|",
          "| Carol’s round 2 | 44.0% | 58.9% | Reference |"]
    for arm in fit.ARMS:
        row=d[arm];text.append(f"| {arm.capitalize()} commands | {pct(row['actor']['weighted_score'])} | {pct(row['heuristic']['weighted_score'])} | {delta(row['heuristic']['against_parent'])} |")
    text+=["","| Frozen opponent | Weight | Two-command PPO | Four-command PPO |","|---|---:|---:|---:|"]
    weights=read(league.OUT/"weights.json")["weights"]
    for op in league.OPPONENTS:
        text.append("| "+" | ".join([op,pct(weights[op])]+[pct(d[a]["heuristic"]["per_opponent"][op]["score"]) for a in fit.ARMS])+" |")
    text+=["","Each score covers 640 full games from BC preview on 16 disjoint roster pairs played in both directions, against five frozen opponents with seeds 2–5. The comparisons pair game, lineups, side and RNG. The intervals resample the 16 roster pairs, conditional on these four training seeds. Inference uses eight root candidates, eight public-information worlds and three turns.","",
          "## What transferred to held-back boards?","",
          f"Of {ranking['initial_reversals']} original reversals on 59 eligible boards, {ranking['replicated_same_reversal']} repeated in the same direction with eight additional draws. The new draws identified {ranking['new_reversals']} total reversals. These probes hold each underlying simulator world fixed and resample continuation choices. Every training position is excluded from this probe.","",
          "| Policy | Correct conditional preferences | Both sides of observed reversals correct | Changed first choice within the four vs parent |","|---|---:|---:|---:|"]
    for arm,x in ranking["counts"].items():
        text.append(f"| {arm} | {x['correct_conditional']}/{ranking['strict_conditional_comparisons']} | {x['correct_on_repeat_reversals']}/{ranking['new_reversals']} | {x['changed_rectangle_pick']}/59 |")
    head=read(root/"head-credit-8.json")
    text+=["",f"The four-command head got the direction of the interaction right on {head['training']['four']['head_sign_matches']}/188 training positions with nonzero effects. On held-back positions with the original four-draw labels, it got {head['heldback']['four']['head_sign_matches']}/23. The two-command control got {head['training']['two']['head_sign_matches']}/188 and {head['heldback']['two']['head_sign_matches']}/23, respectively.","",
       "The follow-up asks whether a network can learn the value of a complete joint order using more independent rollouts, public features of the acting and targeted Pokémon, and gradient updates through the transformer. The full-game league remains the primary outcome.",
       "","[Exact team matrices and actual training schedules](../sketch5-mb-seventy/team-matrices.json) · [Score by seed and fixture](../sketch5-mb-seventy/four-vs-two-screen.json) · [Verification and model fingerprints](verification.json) · [Locked study protocol](protocol.md)"]
    (root/"README.md").write_text("\n".join(text)+"\n")

if __name__=="__main__":main()

