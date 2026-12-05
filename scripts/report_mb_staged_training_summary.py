"""Summarize the paired joint-training experiments from their independently recounted game results."""
import numpy as np

import eval_mb_contextual_move_critic as fixed
import eval_mb_staged_joint_credit as staged

data,league=staged.data,staged.league
DEST=data.ROOT/"results/sketch5-mb-seventy"


def link(study,file="README.md"):
    return f"../{study.OUT.name}/{file}"


def main():
    for mod in (fixed,staged):
        assert (mod.RUN/"report.status").read_text().strip()=="0"
    assert (staged.RUN/"opportunity.status").read_text().strip()=="0"
    direct=data.read(staged.OUT/"selection.json");ctrl=data.read(fixed.OUT/"selection.json")
    for mod in (fixed,staged):
        r=data.read(mod.OUT/"recount.json")
        assert r["scores"]==data.read(mod.OUT/"selection.json")["scores"]
    opportunity=data.read(staged.OUT/"opportunity.json");fit=data.read(staged.OUT/"training.json")
    effects=data.read(fixed.OUT/"held.json")["effects"]
    first=fixed.ARMS[0];both=staged.ARMS[4];separate=staged.ARMS[1];context=fixed.ARMS[-1];public=fixed.ARMS[-2]
    base=direct["scores"][first];coupled=direct["scores"][both];ind=direct["scores"][separate]
    assert abs(base-ctrl["scores"][first])<1e-12
    diff=direct["paired"][both+"/"+separate]
    def fmt(d):return fixed.ev.ev.display(d)
    md=["# Joint training for shortlist proposals and battle moves","",
        f"The four frozen PPO actors used the same eight-command, eight-world, three-turn search and native BC team preview. The first table compares all nine players on the same 256 full games per policy, covering 128 reciprocal team pairs. Later experiments use separate panels. The opponent mixture weighs the two search champions at 32.5% each.","",
        "| Policy | Full-game score | Paired change vs ordinary search, points [95%] |","|---|---:|---:|",
        f"| Ordinary searched PPO | {base:.2%} | Reference |"]
    for i,a in enumerate(fixed.ARMS[1:],1):
        md.append(f"| {fixed.TITLES[i]} | {ctrl['scores'][a]:.2%} | {fmt(ctrl['paired'][a+'/'+first])} |")
    for i,a in enumerate(staged.ARMS[1:],1):
        md.append(f"| {staged.TITLES[i]} | {direct['scores'][a]:.2%} | {fmt(direct['paired'][a+'/'+first])} |")
    shared_moves=sum(r["counts"][1]==1 for r in opportunity["rows"])
    held_rows=data.read(staged.OUT/"held.json")["rows"]
    changed_order=sum(r["eligible"] and r["physical"][1]!=r["physical"][4] for r in held_rows)
    md+=["","## Did the heads help each other?","",
         f"On {shared_moves} of 80 held positions, all three shortlists led ordinary search to the same physical order. On those turns the proposer can receive a different return only if the final chooser uses another move. The two trained players actually submitted different orders on {changed_order} of the 80 held positions.","",
         f"The fully coupled policy scored {coupled:.2%} versus {ind:.2%} for independent training. The paired difference was **{fmt(diff)} points**. The difference-in-differences interaction between passing executed-move credit to the proposer and passing shortlist frequencies to the chooser was {fmt(direct['interaction'])} points.","",
         f"The first chooser changed {fit['first_overrides']} of 384 fitting-menu choices. This changed the proposer's measured terminal target on {fit['changed_target_menus']} menus. The independent and coupled proposals subsequently disagreed on {fit['different_fitted_proposals']} of 128 fitting boards. These intermediate counts measure whether useful information can travel between the two decisions.","",
         f"The fixed-proposer experiment isolates the move critic. On the expanded fitting bank, adding transformer action features changed the full-game score by {fmt(ctrl['paired'][context+'/'+public])} points relative to public mechanics and planner scores. On 80 separate held games the contextual critic changed single-turn terminal score by {fmt(effects[context])} points versus ordinary search.","",
         f"With access to three native endings per candidate and scoring on three independent endings, changing only the shortlist yielded {fmt(opportunity['estimates'][1])} points, changing the final move on the incumbent shortlist yielded {fmt(opportunity['estimates'][2])}, and changing both yielded {fmt(opportunity['estimates'][3])}. These are full-match outcomes after one intervention and incumbent continuation. They describe the information available in the training target.","",
         "## Official promotion decisions",""]
    for mod,sel in ((fixed,ctrl),(staged,direct)):
        official=data.read(mod.OUT/"recount.json")["official"]
        message=", ".join(f"{label} {val['score']:.2%} ({val['games']:,} games)" for label,val in official.items()) or "the candidate stayed on the selection panel"
        title="Fixed proposer" if mod is fixed else "Staged joint training"
        md.append(f"- **{title}.** "+(f"{sel['selected']} advanced to official evaluation and scored {message}." if official else "No candidate met the promotion criteria."))
    md+=["",f"[Fixed-proposer study]({link(fixed)}) · [Staged joint training]({link(staged)}) · [Which decisions can gain terminal score?]({link(staged,'opportunity.md')}) · [Matched battle replays]({link(staged,'first-changes.md')}) · [Exact team pairs, seeds, seats and native fours]({link(staged,'teams.md')})"]
    variance=data.ROOT/"results/sketch5-mb-joint-credit-variance"
    ready=data.ROOT/"runs"/variance.name/"report.status"
    if ready.exists() and ready.read_text().strip()=="0":
        v=data.read(variance/"diagnostic.json")
        error=v["points"][:2]
        md+=["","## Does a cheaper, denser training signal help?","",
             f"On 64 separate training-roster positions, using native next-turn HP, knockouts and immediate finishes as a control variate changed held squared error from {error[0]:.5f} to {error[1]:.5f}. The gain on unused terminal draws from the chosen move changed by {fmt(v['contrasts']['selected_gain'])} points. The target remained the probability of winning the game. [Label estimator and paired comparison](../{variance.name}/README.md)"]
    physical=data.ROOT/"results/sketch5-mb-physical-joint-ppo"
    ready=data.ROOT/"runs"/physical.name/"report.status"
    if ready.exists() and ready.read_text().strip()=="0":
        z=data.read(physical/"selection.json");recount=data.read(physical/"recount.json")
        assert z["scores"]==recount["scores"]
        names=(first,"routejointppo","physicaljointppo")
        vals=[z["scores"][a] for a in names]
        delta=z["paired"]["physicaljointppo/routejointppo"]
        md+=["","## Does joint PPO improve when the same move receives one probability?","",
             f"On a separate 256-game panel, ordinary search scored {vals[0]:.2%}, joint PPO clipped separately on each decision path scored {vals[1]:.2%}, and applying the clip to the probability of the actual submitted move scored {vals[2]:.2%}. The paired physical-minus-route difference was {fmt(delta)} points. Both methods trained the same two residual heads on the same 512 boards. The four underlying transformer checkpoints stayed frozen.","",
             f"The registered decision was **{z['selected'] or 'no candidate advanced'}**. [Distinct-action PPO training and intervals](../{physical.name}/README.md) · [Exact team matrix for this panel](../{physical.name}/teams.md)"]
        for label,val in recount["official"].items():
            md.append(f"The {label} full-game score was {val['score']:.2%} on {val['games']:,} fixtures.")
        components=physical/"components.json"
        if components.exists():
            ab=data.read(components);rates=ab["scores"]
            traces=[data.read(path) for path in (data.ROOT/"runs"/physical.name/"first-change").glob("*.json")]
            assert len(traces)==ab["changed_transcripts"]
            early=[v for v in traces if v["before"]["turn"]<=2]
            better=sum(v["scores"][1]>v["scores"][0] for v in early)
            worse=sum(v["scores"][1]<v["scores"][0] for v in early)
            md+=["",f"In a post-result test on those same fixtures, enabling only the learned proposer scored {rates['physicalproposercomponent']:.2%}, and enabling only the learned chooser scored {rates['physicalchoosercomponent']:.2%}. Changing just the first differing order and handing the remaining game to ordinary search scored {rates['physicalonce']:.2%}. All {ab['changed_transcripts']} changed native input logs were independently replayed. On {len(early)} fixtures the first change occurred by turn two. Changing that order alone improved {better} results and worsened {worse}. [Component effects and first-move interventions](../{physical.name}/components.md)"]
    late=data.ROOT/"results/sketch5-mb-late-joint-ppo"
    ready=data.ROOT/"runs"/late.name/"report.status"
    if ready.exists() and ready.read_text().strip()=="0":
        z=data.read(late/"selection.json");rates=z["scores"];rec=data.read(late/"recount.json")
        assert rates==rec["scores"]
        md+=["","## Does protecting the opening transfer to fresh team pairs?","",
             f"Ordinary search scored {rates[first]:.2%} on a third, distinct 256-game panel. The existing jointly trained policy scored {rates['physicaljointppo']:.2%} throughout the match and {rates['afteropeningjointppo']:.2%} when enabled after turn two. Training only on later decisions and deploying there scored {rates['latefitjointppo']:.2%}. Relative to ordinary search, the late-trained player's paired effect was {fmt(z['paired']['latefitjointppo/'+first])} points.","",
             f"The registered decision was **{z['selected'] or 'no candidate advanced'}**. [Late-phase training and matched controls](../{late.name}/README.md) · [Exact fresh team pairs and both fours](../{late.name}/teams.md)"]
        for label,val in rec["official"].items():md.append(f"The {label} score was {val['score']:.2%} on {val['games']:,} games.")
        pooled=late/"pooled-replays.json"
        if pooled.exists():
            replay=data.read(pooled);pooled_stats=replay["stats"][-1];counts=replay["counts"]
            md+=["","## What to train on next","",
                 f"Across the two fresh panels the same ordinary player scored {pooled_stats['rates'][0]:.2%} and the same physical-order PPO player scored {pooled_stats['rates'][2]:.2%}. Their paired difference was {fmt(pooled_stats['full_vs_search'])} points on 512 games. Replacing only the first differing move scored {pooled_stats['rates'][1]:.2%}, a {fmt(pooled_stats['first_vs_full'])}-point change from using the learned policy for the entire game. This post-result replay analysis used {sum(g['changed'] for g in counts)} independently reproduced changed transcripts.","",
                 "Prioritize the first decision at which a learner in a full game from preview would submit a different pair of moves. On new training rosters, branch both orders with matched simulator and opponent randomness, then return control to the same frozen continuation. Keep every scheduled game in the denominator. Compare training on the first disagreement with a uniformly sampled disagreement from the same games and the same terminal simulation budget. Track whether predicted improvements survive new rosters and complete games before giving the proposer more influence.","",
                 f"[Pooled estimates, independent replay panel and uncertainty](../{late.name}/pooled-replays.md)"]
    new = data.ROOT/"results/sketch5-mb-first-disagreement"
    ready = data.ROOT/"runs"/new.name/"component-report.status"
    if ready.exists() and ready.read_text().strip() == "0":
        z = data.read(new/"selection.json")
        counts = data.read(new/"training-counts.json")
        components = data.read(new/"components.json")
        a, uniform = "firstdisagreementheads", "uniformdisagreementheads"
        assert z["scores"] == data.read(new/"recount.json")["scores"]
        lines = ["## Training on the first actual disagreement", "",
                 f"Ordinary search scored {z['scores'][first]:.2%} on 256 fresh full games. The original ungated challenger scored {z['scores']['physicaljointppo']:.2%}. Selective heads trained on the first disagreement scored {z['scores'][a]:.2%}, versus {z['scores'][uniform]:.2%} for sampling a random disagreement in the same game. The paired first-minus-random effect was {fmt(z['paired'][a+'/'+uniform])} percentage points.", "",
                 f"Of {counts['games']:,} training games, {counts['eligible']} had a differing submitted move. The samplers selected different turns in {counts['different_positions']} games. Each sampler received {counts['nominal_per_sampler']:,} terminal continuations. With the first-trained pair fixed, enabling just the proposer scored {components['rates']['firstproposeronly']:.2%} and enabling just the chooser scored {components['rates']['firstchooseronly']:.2%}. The full-game interaction was {fmt(components['interaction'])} points.", "",
                 f"[First versus random and opponent breakdown](../{new.name}/README.md) · [Full-game head ablation and blind branch values](../{new.name}/components.md) · [Exact rosters, seats and native fours](../{new.name}/teams.md)", ""]
        two = data.ROOT/"results/sketch5-mb-first-joint-credit"
        ready = data.ROOT/"runs"/two.name/"report.status"
        if ready.exists() and ready.read_text().strip() == "0":
            coupled = data.read(two/"selection.json")
            assert coupled["scores"] == data.read(two/"recount.json")["scores"]
            rates = coupled["scores"]
            separate, reach, both = "firstcreditindependent", "firstcreditreach", "firstcredittwoway"
            lines += ["## Does credit need to flow both ways?", "",
                      f"With both learned heads enabled in battle, independent fitting scored {rates[separate]:.2%}, downstream credit alone {rates[a]:.2%}, proposer reach weighting alone {rates[reach]:.2%}, and training with both signals {rates[both]:.2%}. The paired two-way-minus-independent effect was {fmt(coupled['paired'][both+'/'+separate])} points. The factorial interaction was {fmt(coupled['interaction'])} points. The registered decision was **{coupled['selected'] or 'no candidate advanced'}**. [Training comparison and exact fixtures](../{two.name}/README.md)", ""]
        if (two/"replays.json").exists():
            cases = data.read(two/"replays.json")
            lines += [f"The two-way and independently trained pairs played different transcripts on {cases['changed']} of 256 fixtures. Among these, the two-way pair improved {cases['improved']} final outcomes and worsened {cases['worsened']}. [Native replay interventions](../{two.name}/replays.md)", ""]
        wide = data.ROOT/"results/sketch5-mb-eight-order-opportunity"
        ready = data.ROOT/"runs"/wide.name/"report.status"
        if ready.exists() and ready.read_text().strip() == "0":
            comparisons = data.read(wide/"verified.json")["estimates"]
            inventory = data.read(wide/"inputs.json")["counts"]
            lines += ["## What moves could the chooser actually learn?", "",
                      f"Only {inventory['at_least_three_moves']} of {inventory['eligible']} first disagreements gave the two heads three or more distinct orders through their four override paths. On 64 fitting-roster disagreements, choosing with two native outcomes per action and testing on a third gave {fmt(comparisons[0])} points over the original move with the narrow routes, {fmt(comparisons[1])} with all orders in the incumbent menu, and {fmt(comparisons[2])} with all orders in both menus. These are scores after a single intervention with outcome information. [Complete-menu diagnostic and paired uncertainty](../{wide.name}/README.md)", ""]
        full = data.ROOT/"results/sketch5-mb-full-menu-credit"
        ready = data.ROOT/"runs"/full.name/"report.status"
        if ready.exists() and ready.read_text().strip() == "0":
            z = data.read(full/"selection.json")
            assert z["scores"] == data.read(full/"recount.json")["scores"]
            tr = data.read(full/"training.json")
            scores = z["scores"]
            lines += ["## Can the public policy learn to choose from all eight orders?", "",
                      f"On 256 full games ordinary search scored {scores[first]:.2%}. Giving the chooser every order on the original menu scored {scores['allorderschooser']:.2%}. Learning both heads independently scored {scores['allordersseparate']:.2%}, and giving the proposer credit for what the chooser actually submitted scored {scores['allordersjoint']:.2%}. The paired joint-minus-independent difference was {fmt(z['paired']['allordersjoint/allordersseparate'])} points. Downstream feedback changed {tr['changed_targets']} of {tr['proposer_boards']} training targets. [All-order training, roster-excluded estimates and full-game intervals](../{full.name}/README.md)", ""]
        md[2:2] = lines
    (DEST/"staged-joint-training.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":main()

