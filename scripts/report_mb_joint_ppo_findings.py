"""Summarize the prespecified league result alongside follow-up tests of the actor input."""
from pathlib import Path

import mb_belief_action_data as exp

data,league=exp.data,exp.league


def study(name,file):
    return data.read(data.ROOT/"results"/("sketch5-mb-"+name)/file)


def interval(d,key="delta",ci="interval"):
    lo,hi=d[ci]
    return f"{100*d[key]:+.2f} pp [{100*lo:+.2f}, {100*hi:+.2f}]"


def main():
    statuses={}
    for name,stages in {
        "belief-action-ppo":("data","roots","forecast","ppo","select","screen","report","branch_learning","forecast_replays","team_matrix","action_sampling"),
        "belief-input-ablation":("lock","games","report","diagnostic"),
        "residual-reply-ppo":("data","training","parity","select","screen","report","dependence","evaluation_recovered"),
        "forecast-joint-credit":("roots","fit","games","select","screen","report","completed_evaluation"),
        "simultaneous-response":("roots","fit","validation","report","diagnostic")}.items():
        statuses[name]={k:int((data.ROOT/"runs"/("sketch5-mb-"+name)/(k+".status")).read_text()) for k in stages}
        assert not any(statuses[name].values())
    select=study("belief-action-ppo","selection.json")
    check=study("belief-action-ppo","verified.json")
    original=study("reply-selection","verified.json")["screen"]
    s=check["screen"];assert s["games"]==original["games"]==640
    d=s["against_incumbent"]
    mask=study("belief-input-ablation","comparison.json")
    shift=study("belief-action-ppo","branch-learning/step-4.json")["metrics"]["beliefactionppo"]
    forecast=study("residual-reply-ppo","decision.json")
    threat=study("forecast-joint-credit","selection.json")
    lines=["# Joint PPO for the two allied Pokémon", "",
       f"**Keep the incumbent for league play.** PPO with the auxiliary opponent-prediction task scored {select['scores']['beliefactionppo']:.2%} on 128 selection games. On the separate frozen league it scored **{s['weighted_score']:.2%}**, versus **{original['weighted_score']:.2%}** for the incumbent. The paired difference was {interval(d,'weighted_delta','paired_95_ci')}. The 70% threshold for independent confirmation was missed.", "",
       "One actor selects both allied moves and targets from eight legal pairs that search has evaluated. PPO updates this final choice from the game outcome. All three arms played 256 opening games per seed, using checkpoint seeds 2–5, a schedule drawn from 274 fitting rosters, native BC preview on each side and the incumbent search budget. The belief arm also trained a public opposing-move predictor and passed its expected move embedding to the actor. A third arm added 1,216 matched terminal outcomes per seed for alternative allied commands. Those outcomes are additional supervision.", "",
       "| Challenger | Weighted selection score | Fresh 640-game development score |","|---|---:|---:|"]
    for arm,name in (("incumbent","Incumbent"),(*exp.ARMS[:1],"Terminal PPO"),(exp.ARMS[1],"PPO + opponent prediction"),(exp.ARMS[2],"PPO + prediction + paired returns"),(exp.ARMS[1]+"guided","PPO prediction also guides simulated replies"),(exp.ARMS[2]+"guided","Paired PPO prediction also guides simulated replies")):
        measured=original["weighted_score"] if arm=="incumbent" else s["weighted_score"] if arm==select["selected"] else None
        lines.append(f"| {name} | {select['scores'][arm]:.2%} | "+(f"{measured:.2%}" if measured is not None else "—")+" |")
    lines+=["","The 128 games comprise 64 different reciprocal roster pairs and 57 teams. There are 32 games per seed. The league uses 16 separate fixed roster pairs in both directions, with 128 games per opponent across the four seeds. A draw counts as half a win. Repeated use of the development league makes comparisons exploratory. [Exact selection team matrix, fours and species](team-matrix.md) · [640-game opponent and team schedule](../sketch5-mb-contextual-reply-learning/team-matrices.json)", "",
       "| Opponent | League weight | Incumbent wins / 128 | Belief PPO wins / 128 |","|---|---:|---:|---:|"]
    weights=data.read(league.OUT/"weights.json")["weights"]
    for op in league.OPPONENTS:
        lines.append(f"| {op} | {weights[op]:.2%} | {original['per_opponent'][op]['wins']} | {s['per_opponent'][op]['wins']} |")
    lines+=["","## What the forecast contributed","",
        f"On the 128 selection games, setting the selected actor's forecast embedding to zero scored {mask['scores']['zero']:.2%}. Replacing it with the same checkpoint's fitting-set mean scored {mask['scores']['fitting_mean']:.2%}. The constant-mean version changed {mask['paired']['fitting_mean']['changed']} full transcripts, improving {mask['paired']['fitting_mean']['improved']} results and worsening {mask['paired']['fitting_mean']['worsened']}. This intervention leaves the learned encoder and all PPO weights intact. It tests the influence of the live input. [Matched inference interventions](../sketch5-mb-belief-input-ablation/README.md)", "",
        f"On 64 separately held-out boards with eight natural continuations per command, belief PPO changed the greedy command on {shift['changed']['mean']:.1%} of decisions. Its greedy branch effect was {interval(shift['greedy_gain'],'mean')}. Masking the forecast moved {shift['belief_mass']['mean']:.2%} of action probability on average. The direct neural forecaster predicted the complete visible opposing move-and-target pair correctly on {forecast['exact'][2]:.2%} of held-out decisions versus {forecast['exact'][0]:.2%} for the incumbent's legal reply model after applying frozen opponent weights. [Matched forecast measurements](../sketch5-mb-residual-reply-ppo/README.md) · [Learning curves and matched terminal outcomes](branch-learning.md)", "",
        f"A separate test attached the stronger legal forecast directly to tactical features for Protect, switching and targeting. Its 128-game score was {threat['scores']['legaljointcredit']:.2%}, versus {threat['scores']['incumbent']:.2%} for the incumbent. [Tactical features and matches](../sketch5-mb-forecast-joint-credit/README.md) · [Strategic reply weighting at the same search budget](../sketch5-mb-simultaneous-response/README.md)", "",
        "## Which experiment would distinguish the remaining explanations?", "",
        "Cross two training choices at fixed budgets. First, turn the opponent-prediction loss on or off. Second, give or withhold the prediction embedding when the allied actor selects its move. The existing plain PPO and belief PPO supply two diagonal cells. The two missing cells distinguish whether auxiliary supervision improves shared board features and whether the live forecast helps the actor handle specific threats. Keep one actor choosing the joint move, keep the incumbent reply model inside search, and score the four policies on fresh matched openings. Treat the 70% development and confirmation thresholds as the deployment decision.", "",
        "[First differing moves on a win and a loss](forecast-differences.md) · [Full-game statistical comparisons](selection.json) · [Frozen-league verification](verified.json)"]
    factorial=data.ROOT/"results/sketch5-mb-belief-training-factorial"
    status=data.ROOT/"runs/sketch5-mb-belief-training-factorial/report.status"
    if status.exists() and int(status.read_text())==0:
        f=data.read(factorial/"selection.json");v=f["scores"];interaction=f["paired"]["interaction"]
        start=lines.index("## Which experiment would distinguish the remaining explanations?")
        lines[start:]=["## What happened when the two training choices were separated?", "",
            f"On 128 new, reciprocal full games, the incumbent scored {v['incumbent']:.2%}. With the forecast input masked, terminal PPO scored {v['searchterminalppo']:.2%} and turning on the auxiliary loss scored {v['auxiliarylossonlyppo']:.2%}. With forecast input enabled, PPO without the auxiliary loss scored {v['forecastinputonlyppo']:.2%} and the complete belief model scored {v['beliefactionppo']:.2%}. The paired interaction between the two factors was {interval(interaction)}. All four checkpoints used the same 256 training games per seed.", "",
            "[Complete 2×2 results and paired comparisons](../sketch5-mb-belief-training-factorial/README.md) · [Fresh roster matrix and actual native fours](../sketch5-mb-belief-training-factorial/team-matrix.md) · [First different moves in a win and a loss](forecast-differences.md) · [Original frozen-league verification](verified.json)"]
        g=data.read(factorial/"verified.json")
        if g["screen"] and g["screen"]["weighted_score"]>original["weighted_score"]:
            candidate=f["selected"];new=g["screen"]["weighted_score"]
            lines[2]=f"**{candidate} recorded the highest development score in this study at {new:.2%}, versus {original['weighted_score']:.2%} for the incumbent.** The original joint belief-PPO model scored {s['weighted_score']:.2%} on the same 640-game league."
            if g["confirmation"]:lines[2]+=f" Its separate confirmation score was {g['confirmation']['weighted_score']:.2%}."
    (exp.OUT/"findings.md").write_text("\n".join(lines)+"\n")
    league.write_locked(exp.OUT/"findings-stages.json",statuses)


if __name__=="__main__":
    main()

