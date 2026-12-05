"""Render the learning curve and study notes from individually verified checkpoints."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mb_potential import ARMS, OUT, STEPS
from mb_policy_iteration_eval import SPEC

LABEL = {"terminal":"Terminal only","shaped":"Potential shaping","critic":"Potential in critic only"}
COLOR = {"terminal":"#315680","shaped":"#af4b25","critic":"#157965"}


def render():
    summaries = [json.loads((OUT/f"summary-{k}.json").read_text()) for k in STEPS if (OUT/f"summary-{k}.json").is_file()]
    if not summaries: return
    cal=json.loads((OUT/"calibration.json").read_text())
    teams=json.loads((OUT/"rosters.json").read_text())
    budgets=[r["steps"] for r in summaries]
    lines=["# Does a denser reward help Carol’s round-2 PPO battle policy?","",
           f"Completed checkpoints: {', '.join(f'{k:,}' for k in budgets)} new on-policy decisions per arm per seed. The endpoints locked in advance are 16,384 and 262,144 decisions.",
           "","## Wins against released VGC-Bench BC","",
           "All entries use the same 2,048 fixtures at every budget. Both sides use native BC four-of-six preview. The actor selects its highest-probability legal joint command.",
           "","| New decisions | Terminal only | Shaping | Critic only | Shaping minus terminal, points | Critic only minus terminal, points |",
           "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    def ci(data,level):
        lo,hi=data[level]
        return f"{data['percent']:+.2f} [{lo:+.2f}, {hi:+.2f}]"
    for s in summaries:
        k=s["steps"]; b=s["bc"]; e=s["paired_pp"]
        scores=[f"{b[a]['wins']} ({b[a]['percent']:.2f}%)" for a in ARMS]
        level="ci97_5" if k in (STEPS[0],STEPS[-1]) else "ci95"
        lines.append("| "+" | ".join([f"{k:,}",*scores,ci(e["shaped-terminal"],level),ci(e["critic-terminal"],"ci95")])+" |")
    lines+=["","The two primary shaping endpoints use paired 97.5% intervals. Other comparisons use nominal paired 95% intervals. All intervals resample the two roster pools and condition on the four training seeds. [Preregistered design](protocol.md)","","## Mirrored head-to-head games","","Each pair played 1,024 games per checkpoint. The two actors exchanged controllers on the same teams, four-Pokémon lineups, seats and simulator seed. Intervals use the paired matchup score, with draws counting one half.","","| New decisions | First policy vs. second | Wins–losses–draws | Score, % [95% interval] |","| ---: | --- | ---: | ---: |"]
    for s in summaries:
        for pair,x in s["head_to_head"].items():
            a,b=pair.split("-")
            lo,hi=x["ci95"]
            lines.append(f"| {s['steps']:,} | {LABEL[a]} vs. {LABEL[b]} | {x['wins']}–{x['losses']}–{x['ties']} | {x['percent']:.2f} [{lo:.2f}, {hi:.2f}] |")
    lines+=["","## Reward and calibration","",
            "The frozen potential predicts terminal score from the released BC critic’s public pre-action embedding. A logistic model trained on 1,024 archived training-pool battles, weighting each battle equally. The model sees only the acting player’s observation at that decision, including its own team and public opponent information. Its held-out check used 128 separate battles from the training roster pools.",
            "",f"Validation Brier score was {cal['frozen']['brier']:.4f} versus {cal['constant']['brier']:.4f} for constant training prevalence. Mean predicted score was {100*cal['validation_predicted']:.2f}% versus {100*cal['validation_observed']:.2f}% observed. [Calibration and reliability bins](calibration.json)","",
            "All arms inherit the actor and critic from Carol’s checkpoint. Shaped PPO adds γΦ(next) − Φ(now) in terminal-reward units, with zero potential at true terminals. Critic-only PPO uses terminal rewards and a trainable coefficient on that same Φ in its value head. The coefficient starts at zero. Its strength measures how much of the supplied feature the critic learned to use. All arms receive fresh on-policy action samples with matched training schedules and decision budgets. The first 512 states and actions match by hash within each seed. The shaping implementation checks the temporal-difference equivalence against a shifted baseline on every update.",
            "","| New decisions | Critic feature coefficient by seed (2 / 3 / 4 / 5) |","| ---: | --- |"]
    for s in summaries:
        co=[s["training_checks"][str(seed)]["critic_coefficient"] for seed in range(2,6)]
        lines.append(f"| {s['steps']:,} | "+" / ".join(f"{x:.4f}" for x in co)+" |")
    audit=json.loads((OUT/"reward-audit.json").read_text())
    lines+=["",f"Across the 128 validation battles, terminal-only rewards were nonzero on {audit['raw_nonzero']} of {audit['decisions']:,} decisions. Potential shaping added feedback on all {audit['nonterminal_decisions']:,} nonterminal decisions at a 10⁻⁶ tolerance. Its median absolute magnitude was {audit['median_abs_nonterminal']:.3f} in terminal-reward units. The discounted shaping terms summed to the negative starting potential in every game (maximum error {audit['max_telescope_error']:.2g}). [Reward-density check](reward-audit.json)"]
    lines+=["","## Exact team matrix","",
            "Training crosses the two training pools with reciprocal assignments against frozen BC. Each new test team in A plays each new team in B, and each policy pilots each roster. Selection excluded 164 earlier rosters and limited shared species to three. [Team sheets and hashes](rosters.json)","",
            "| Pool | Teams |","| --- | --- |"]
    for key,values in (("Training A",SPEC["own_train"]),("Training B",SPEC["foe_train"]),("New test A",teams["test_a"]),("New test B",teams["test_b"])):
        lines.append(f"| {key} | "+", ".join(Path(t).stem for t in values)+" |")
    lines+=["","## Data",""]
    for k in budgets:
        lines.append(f"- {k:,} decisions. [Paired intervals and four seed results](summary-{k}.json) · [Game records](games-{k}.csv.gz)")
    lines+=["","![Learning curves against released BC](learning-curve.png)"]
    tmp=OUT/".README.tmp"; tmp.write_text("\n".join(lines)+"\n"); tmp.replace(OUT/"README.md")
    fig,ax=plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
    for a in ARMS:
        y=[s["bc"][a]["percent"] for s in summaries]
        ax[0].plot(budgets,y,"o-",label=LABEL[a],color=COLOR[a])
    for off,a in ((.96,"shaped"),(1.04,"critic")):
        xs=[k*off for k in budgets]
        e=[s["paired_pp"][a+"-terminal"] for s in summaries]
        y=[v["percent"] for v in e]
        bounds=[v["ci97_5" if a=="shaped" and k in (STEPS[0],STEPS[-1]) else "ci95"] for k,v in zip(budgets,e)]
        ax[1].errorbar(xs,y,yerr=[[v-l for v,(l,h) in zip(y,bounds)],[h-v for v,(l,h) in zip(y,bounds)]],fmt="o-",capsize=3,color=COLOR[a])
    ax[0].set_ylabel("Win rate vs. BC (%)")
    ax[0].legend(fontsize=8)
    ax[1].set_ylabel("Paired change vs. terminal (points)")
    ax[1].axhline(0,color="0.5",lw=1)
    for a in ax:
        a.set_xscale("log",base=2)
        a.set_xticks(STEPS,labels=["16,384","65,536","262,144"]); a.set_xlim(STEPS[0]*.8,STEPS[-1]*1.2)
        a.set_xlabel("Additional PPO decisions per seed"); a.grid(axis="y",alpha=.2)
    fig.savefig(OUT/"learning-curve.png",dpi=160)
    plt.close(fig)

if __name__=="__main__":
    render()
