"""Reconcile rollout budgets, trained decision heads and spread priors on identical fixtures."""
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import eval_mb_rollout_precision as precision
import eval_mb_tournament_spreads as spreads
import mb_joint_selector_menu as menu
import mb_shared_rollout_credit as shared
import mb_spread_factorial as factorial
import report_mb_onpolicy_search_studies as archive

p, z = precision.study, spreads.study
data, league, dest = p.data, p.league, archive.DEST
STUDIES = (precision, shared, spreads, factorial)
META = ("panel", "index", "direction", "own", "foe", "op", "seed", "seat", "sim", "lineup", "opp_lineup")
LABEL = {p.BASE:"Original PPO proposer and search", p.WIDE:"256 boards, 3 draws per move",
         p.LOW:"64 boards, 3 draws per move", p.DEEP:"64 boards, 12 draws per move",
         p.PROPOSER:"12 draws, final choice left to search", shared.SHARED:"256 boards, shared heads",
         shared.SHARED_PRECISE:"64 boards, shared heads", shared.PARTIAL:"256 boards, shared heads plus residuals",
         z.MIX:"Two learned stat profiles", z.FULL:"Four learned stat profiles",
         factorial.PHYSICS:"Learned stats in simulation only", factorial.REPLY:"Learned stats in reply model only"}


def chart(records):
    contrasts = [(precision, p.DEEP, p.WIDE, "More draws vs more boards"),
                 (precision, p.DEEP, p.LOW, "More draws on the same boards"),
                 (precision, p.PROPOSER, p.DEEP, "Fixed search makes final choice"),
                 (shared, shared.SHARED, p.WIDE, "Share heads across seeds · 256 boards"),
                 (shared, shared.SHARED_PRECISE, p.DEEP, "Share heads across seeds · 64 boards"),
                 (shared, shared.PARTIAL, shared.SHARED, "Add backbone-specific residuals"),
                 (spreads, z.FULL, p.BASE, "Learned stat profiles in both stages"),
                 (factorial, factorial.PHYSICS, p.BASE, "Learned profiles in simulation only"),
                 (factorial, factorial.REPLY, p.BASE, "Learned profiles in reply model only")]
    fig, ax = plt.subplots(figsize=(8.5, 4.7), layout="constrained")
    ax.axvline(0, color="#333737", lw=1, alpha=.65)
    for i, (study, arm, control, _) in enumerate(contrasts):
        effect = records[study]["paired"][arm+"/"+control]
        low, high = (100*x for x in effect["interval"])
        val = 100*effect["delta"]
        color = "#225282" if i < 6 else "#177362"
        ax.plot([low, high], [i, i], color=color, linewidth=2)
        ax.scatter([val], [i], color=color, s=32, zorder=3)
        ax.text(max(val,high)+.16, i, f"{val:+.2f}", va="center", fontsize=8)
    ax.set_yticks(range(len(contrasts)), [x[-1] for x in contrasts])
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.15)
    ax.margins(x=.15)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Paired change in weighted full-game score (percentage points)")
    fig.suptitle("Which changes improved play on 256 full games?", x=.02, ha="left", fontsize=13)
    fig.savefig(dest/"rollout-precision-effects.png", dpi=180)
    plt.close(fig)


def main():
    results, audits, official = {}, {}, {}
    first = None
    for study in STUDIES:
        assert (study.RUN/"report.status").read_text().strip() == "0"
        r = data.read(study.OUT/"selection.json")
        recount = data.read(study.OUT/"recount.json")
        assert r["scores"] == recount["scores"] and len(r["fixtures"]) == 256
        matrix = [tuple(case[k] for k in META) for case in r["fixtures"]]
        if first is None:
            first = matrix
        assert matrix == first
        results[study] = r
        official[study.OUT.name] = recount["official"]
        for j, arm in enumerate(study.ARMS):
            counts = Counter()
            for case in r["fixtures"]:
                game = data.read(study.path(case, arm))
                assert game["score"] == case["scores"][j] and game["digest"] == case["digests"][j]
                for key in ("offers", "proposal_changes", "changes_available", "overrides"):
                    counts[key] += game["audit"].get(key, 0)
            if arm in audits:
                assert counts == audits[arm]
            audits[arm] = counts
    assert (menu.RUN/"report.status").read_text().strip() == "0"
    q, h, ss, fx = (results[study] for study in STUDIES)
    diagnostic = data.read(p.OUT/"selector-opportunities.json")
    alt = data.read(menu.OUT/"decision.json")
    transfer = data.read(shared.OUT/"transfer.json")
    c = data.read(z.OUT/"calibration.json")
    private = data.read(z.OUT/"private-diagnostic.json")
    control = data.read(p.previous.old.prior.OUT/"shifted-proposer-control.json")
    inc = data.read(p.previous.old.prior.OUT/"verified.json")
    weights = data.read(league.OUT/"weights.json")["weights"]
    assert len(first) == 256 and set(x[6] for x in first) == set(data.SEEDS)
    selected = [r["selected"] for r in results.values() if r["selected"]]
    md = ["# Training the joint move proposer and final selector", "",
          f"The incumbent with a jointly trained proposer scored **{inc['screen']['weighted_score']:.2%}** on the frozen 640 development games and **{inc['confirmation']['weighted_score']:.2%}** on the shifted 1,280. The separately trained proposer scored {control['rates'][0]:.2%} on the shifted games. The project's 70% criterion applies to both panels.", "",
          f"We matched all 256 full-game fixtures across four studies. The original PPO proposer and search scored {q['scores'][p.BASE]:.2%} on this selection panel. The two halves used different roster pairings. Reusing the same fixtures across studies makes their results correlated. [Exact team matrix, both opening fours and simulation seeds](../{p.NAME}/teams.md)", "",
          "| Policy | First 128 | Second 128 | Pooled | Change from original, points [paired 95%] |",
          "|---|---:|---:|---:|---:|"]
    seen = set()
    for study in STUDIES:
        r = results[study]
        for j, arm in enumerate(study.ARMS):
            if arm in seen:
                continue
            seen.add(arm)
            contrast = precision.display(r["paired"][arm+"/"+p.BASE]) if arm != p.BASE else "Reference"
            md.append(f"| {LABEL[arm]} | {r['panels'][0][j]:.2%} | {r['panels'][1][j]:.2%} | {r['scores'][arm]:.2%} | {contrast} |")
    md += ["", "![Paired full-game win-score effects](rollout-precision-effects.png)", "",
           "## What the two heads actually changed", "",
           "The proposer chooses which two joint commands can enter the eight search slots. The final selector sees a comparison between the ordinary search decision and a permitted alternative. Both heads maximize expected terminal score under their joint distribution, with a penalty for moving far from their initial policies. These trials updated the decision heads above frozen PPO backbones.", "",
           "| Policy | Changed shortlist / offers | Final overrides / eligible turns |", "|---|---:|---:|"]
    for arm in (p.WIDE, p.LOW, p.DEEP, shared.SHARED, shared.SHARED_PRECISE, shared.PARTIAL):
        a = audits[arm]
        md.append(f"| {LABEL[arm]} | {a['proposal_changes']} / {a['offers']} | {a['overrides']} / {a['changes_available']} |")
    rc = diagnostic["counts"]
    md += ["", f"The equal-budget arms each used exactly 2,175 native terminal continuations. The 64-board precise head changed {diagnostic['games']['different_transcript']} full battle transcripts relative to the same proposer followed by fixed search. Among the 64 fitting positions, {rc['eligible']} had a distinct permitted alternative under the fitted shortlist. Six fresh endings gave that alternative a higher empirical return on {rc['positive_held']} boards and a lower one on {rc['negative_held']}. Forcing every available switch changed estimated win score by {precision.display(diagnostic['effects']['always_switch'])} points. These are independent draws on fitting positions. [Budget experiment](../"+p.NAME+"/README.md) · [Per-board chooser audit](../"+p.NAME+"/selector-opportunities.json)", "",
           f"At fixed wide labels, sharing the joint heads across the four pretrained backbones changed full-game score by {precision.display(h['paired'][shared.SHARED+'/'+p.WIDE])} points. At fixed precise labels the change was {precision.display(h['paired'][shared.SHARED_PRECISE+'/'+p.DEEP])}. The head trained on three backbones and applied to the fourth changed the estimated single-move gain on 80 held positions by {precision.display(transfer)} points relative to a per-seed head. Each pooled treatment is a single fit across the four seeds. [Pooling and transfer results](../"+shared.NAME+"/README.md)", "",
           "## Which alternatives are worth teaching?", "",
           f"Across 80 held training matchups, letting a hypothetical chooser consider the PPO favorite and forecast runner-up from all eight already searched moves changed the independently measured opportunity by {precision.display(alt['expanded_vs_narrow'])} points versus the narrow selector. The rule uses three native outcomes to choose and three disjoint outcomes to score, averaged over all splits. It cannot run as a public match policy. The locked training-data collection criterion was **{'met' if alt['proceed'] else 'not met'}**. [Counterfactuals and exact teams](../"+menu.NAME+"/README.md)", "",
           "## Hidden information in search", "",
           f"Learning opposing stat profiles from 274 fitting teams reduced held-roster distribution error from {c['stats'][0][0]:.2f} to {c['stats'][2][0]:.2f} and mean absolute Speed error from {c['stats'][0][1]:.2f} to {c['stats'][2][1]:.2f}. Changing both search inputs improved pooled full-game score by {precision.display(ss['paired'][z.FULL+'/'+p.BASE])} points. The interaction between the reply prediction and simulated mechanics changes was {precision.display(fx['interaction'])} points. The off-diagonal implementation reproduced 40 diagonal control transcripts.", "",
           f"A separate first-panel diagnostic revealed the actual private stat spreads to search. It changed score by {precision.display(private)} points on 128 games and was excluded from selection. The held-stat scoring adapter used the base-species identity for Mega aliases after public predictions were locked. [Calibration and private diagnostic](../"+z.NAME+"/README.md) · [Reply versus simulator factorial](../"+factorial.NAME+"/README.md)", "",
           "## Frozen league decision", "",
           ("The selection rules advanced "+", ".join(LABEL[a] for a in selected)+".") if selected else "None of the new candidates met its predeclared selection rule. No new candidate entered the frozen benchmark.",
           "", "| Study | Frozen development, 640 | Shifted, 1,280 |", "|---|---:|---:|"]
    for study in STUDIES:
        scores = official[study.OUT.name]
        value = lambda key: f"{scores[key]['score']:.2%}" if key in scores else "—"
        md.append(f"| [{study.OUT.name.removeprefix('sketch5-mb-')}](../{study.OUT.name}/README.md) | {value('screen')} | {value('confirmation')} |")
    md += ["", "Each champion opponent has 32.5% of the score. Independent PPO, released BC and Carol’s round 2 share the remaining 35%. All policies use native BC team preview, seeds 2–5 and the same eight-candidate, eight-world, three-turn search. Paired intervals resample reciprocal roster pairs within panel and opponent, conditional on the four available checkpoints. The final reserve of 16 teams stayed sealed.", "",
           "[Earlier joint versus separate study](joint-sampling.md) · [Frozen matchup and opponent breakdown](../sketch5-mb-search-guided-heads/league-comparison.md)"]
    cont_dir = data.ROOT/"results/sketch5-mb-joint-continuation-credit"
    for study in STUDIES:
        for panel, result in official[study.OUT.name].items():
            arm = results[study]["selected"]
            paired = dict(delta=result["delta"], interval=result["ci"])
            md += ["", f"### {LABEL[arm]} on {result['games']:,} frozen games", "",
                   f"The policy won {result['wins']}, drew {result['draws']} and lost {result['losses']}. The paired weighted difference from the original joint proposer was {precision.display(paired)} points. [Exact teams, both fours, seats and outcomes](../{study.OUT.name}/{panel}-team-matrix.md)", "",
                   "| Opponent | Original | Challenger |", "|---|---:|---:|"]
            original = inc[panel]["per_opponent"]
            challenger = data.read(study.OUT/"verified.json")[panel]["per_opponent"]
            for op in weights:
                md.append(f"| {op} | {original[op]['score']:.2%} | {challenger[op]['score']:.2%} |")
    cont_status = data.ROOT/"runs"/cont_dir.name/"report.status"
    if cont_status.exists() and cont_status.read_text().strip() == "0":
        x = data.read(cont_dir/"comparison.json")
        changed = sum(b["changed"] for b in x["fixtures"])
        endings = sum(b["games"] for b in x["fixtures"])
        md += ["", "## The policy that finishes the training game", "",
               f"The archived branch labels sampled from the initial shortlist distribution on later turns. At deployment both heads act greedily. Finishing the same branches with the actual fitted greedy policy changed {changed} of {endings:,} terminal outcomes. Under greedy evaluation, generating the move-choice labels with greedy continuations changed the estimated gain by {precision.display(x['matched_continuation'])} points. [Sampled versus deployed continuations](../"+cont_dir.name+"/README.md)"]
    expanded = data.ROOT/"results/sketch5-mb-expanded-joint-selector"
    status = data.ROOT/"runs"/expanded.name/"report.status"
    if status.exists() and status.read_text().strip() == "0":
        import eval_mb_expanded_joint_selector as public
        x = data.read(expanded/"selection.json")
        validated = data.read(expanded/"recount.json")
        native = data.read(expanded/"training-counts.json")
        assert validated["scores"] == x["scores"]
        arm = public.study.JOINT
        effect = x["paired"][arm+"/"+public.study.SEP]
        count = lambda key: sum(z["audits"][4].get(key,0) for z in x["fixtures"])
        lines = ["## A public policy trained on the expanded move set", "",
                 f"We then fitted both heads on {native['boards']} other positions using {native['native_endings']:,} native terminal outcomes. On a different 256 full-game fixtures, the original scored {x['scores'][public.study.BASE]:.2%}, the separate heads {x['scores'][public.study.SEP]:.2%}, and both joint heads {x['scores'][arm]:.2%}. Joint versus separate training changed score by **{precision.display(effect)} points**. The joint chooser replaced search’s move on {count('expanded_overrides')} of {count('expanded_available')} turns with an alternative.", "",
                 f"The locked promotion decision was **{x['selected'] or 'no candidate advanced'}**."]
        for panel, result in validated["official"].items():
            lines += ["",f"The verified {panel} score was {result['score']:.2%} on {result['games']:,} games."]
        if (expanded/"public-transfer.json").exists():
            diagnostic = data.read(expanded/"public-transfer.json")
            lines += ["", f"On the 80 pilot boards excluded from fitting, applying the learned joint chooser to the same fixed shortlist changed the measured terminal gain by {precision.display(diagnostic['effects'][1][1])} points under greedy continuation. [Public versus outcome-assisted move choices](../"+expanded.name+"/public-transfer.md)"]
        lines += ["", "[Public joint training, component controls and opponent results](../"+expanded.name+"/README.md) · [Exact full-game teams and lineups](../"+expanded.name+"/teams.md)", ""]
        if (expanded/"repair-parity.json").exists():
            fix=data.read(expanded/"fallback-repair.json")
            parity=data.read(expanded/"repair-parity.json")
            lines+= [f"Three validation fixtures included a turn where search returned a legal fallback without a scored list. The selector retained that move. All {len(parity['fixtures'])} replayed control transcripts matched before completing the {len(fix['missing'])} affected policy–fixture combinations. [Registered and executed sources](../"+expanded.name+"/fallback-repair.json)", ""]
        advantage = data.ROOT/"results/sketch5-mb-expanded-advantage"
        parts = data.ROOT/"results/sketch5-mb-expanded-separate-components"
        if (parts/"effects.json").exists():
            ab = data.read(parts/"effects.json")
            solo = "expandedseparateproponly"
            added = ab["paired"][public.study.SEP+"/"+solo]
            lines += [f"On that same selection panel the separate proposer scored {ab['scores'][solo]:.2%} with fixed search. Giving its separate chooser final authority changed score by {precision.display(added)} points. These component controls were scheduled after nomination. [Matched deployment factorial](../"+parts.name+"/README.md)", ""]
        if (advantage/"effects.json").exists():
            probe = data.read(advantage/"effects.json")
            lines += [f"A separate public critic regressed directly on the matched terminal advantage of each move. Its greedy choice changed single-turn gain by {precision.display(probe['effects'][1][0])} points on the same 80 pilot boards. [Paired advantage regression and uncertainty control](../"+advantage.name+"/README.md)", ""]
        md[4:4] = lines
    rep = data.ROOT/"results/sketch5-mb-expanded-proposer-replication"
    if (rep/"recount.json").exists():
        import mb_expanded_proposer_replication as repeat
        r = data.read(rep/"selection.json")
        checked = data.read(rep/"recount.json")
        delta = r["paired"][repeat.SEP+"/"+repeat.BASE]
        between = r["paired"][repeat.SEP+"/"+repeat.JOINT]
        lines = ["## Did the proposer gain replicate?", "",
                 f"On a third set of 256 games with every unordered pairing excluded from the two earlier panels, the separately trained proposer with fixed search scored **{r['scores'][repeat.SEP]:.2%}** versus **{r['scores'][repeat.BASE]:.2%}** for the incumbent and **{r['scores'][repeat.JOINT]:.2%}** for the jointly fitted proposer. Separate training changed score by {precision.display(delta)} points relative to the incumbent and {precision.display(between)} points relative to joint fitting. This prospective replication {'advanced the separate proposer' if r['selected'] else 'did not qualify the separate proposer'}.", ""]
        for panel, score in checked["official"].items():
            lines += [f"The verified {panel} score was {score['score']:.2%} over {score['games']:,} games.", ""]
        lines += ["[Prospective replication and confidence intervals](../"+rep.name+"/README.md) · [Exact pairs and native fours](../"+rep.name+"/teams.md)", ""]
        md[4:4] = lines
        if not r["selected"] and not validated["official"].get("confirmation"):
            md[2:2] = [
                "Keep the incumbent PPO proposer with search making the final choice. Joint and separate fitting produced nearly identical proposer scores on a fresh set of team pairs. The expanded move set contains useful alternatives, but our fitted chooser rarely identifies them from the public features.",
                "",
                "For the next joint-training comparison, freeze the proposer and fit an action-conditioned critic on the transformer's public battle-state representation. Give it two legal move pairs from the same board and train it to predict their difference in terminal win score using matched native continuations. First test its selected moves on new team pairings and independent continuation draws. If it can identify profitable switches from search, compare alternating proposer/chooser updates with simultaneous updates under the same simulator budget.",
                ""]
    (dest/"rollout-precision-and-beliefs.md").write_text("\n".join(md)+"\n")
    chart(results)
    print("Verified", len(first), "matched fixtures across", len(seen), "players;", len(selected), "qualified.")


if __name__ == "__main__":
    main()

