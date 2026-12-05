"""Write the joint-training league table from complete paired scores on Sketch5."""
import json
import math
from collections import Counter
from pathlib import Path

import mb_benchmark_league as league
import mb_pair_outcome_data as source
import mb_rectangle_data as rectangle
from eval_mb_seventy import OUT,SEARCH_STEPS,GROUNDED
from report_mb_benchmark_league import score
from compare_mb_benchmark_league import compare

NAMES={"two":"Two-command feedback + PPO","four":"Four-command feedback + PPO",
       "payoffaverage":"Opponent-averaged allied payoff","payoffconditional":"Reply-conditioned allied payoff",
       "reserveleaf":"Frozen position value for mandatory replacements","reservereturn":"Learned terminal value for mandatory replacements",
       "payoffandreserve":"Reply-conditioned moves and learned replacements",
       "payoffnatural":"Natural-reply terminal credit","payoffaugmented":"Natural and forced-reply terminal credit",
       "detachedbelief":"Opponent forecast with detached terminal gradient",
       "jointreturnbelief":"Joint terminal gradient for opposing replies and allied moves",
       "naturalwide":"Natural returns from wider board coverage","naturaldeep":"Natural returns from deeper board sampling",
       "terminalbudgetppo":"Equal-outcome-budget terminal PPO","pairedreturnppo":"Proposal PPO with paired joint returns",
       "terminalshortppo":"Short terminal PPO","globalhorizon":"Learned constant search horizons",
       "actionhorizon":"Action-dependent search horizons","lasthorizon":"Third simulated turn only",
       "proposalshortlist":"PPO shortlist with incumbent final prior","proposalprior":"Incumbent shortlist with PPO final prior",
       "publicprotectstreak":"Correct public Protect streaks","publicswitchhazards":"Restore public switch hazards",
       "publicstreakandhazards":"Correct Protect streaks and public switch hazards",
       "scaledpairedppo":"Joint PPO update calibrated on unused terminal draws",
       "confidentadd":"Correct confident choices with per-ally values","confidentpair":"Correct confident choices with a partner interaction",
       "searchterminalppo":"PPO on the final search choice","beliefactionppo":"PPO conditioned on opposing moves",
        "pairedbeliefactionppo":"Belief PPO with paired terminal returns","beliefactionppoguided":"Belief PPO guiding search replies",
        "pairedbeliefactionppoguided":"Paired belief PPO guiding search replies","residualreplyonly":"Learned correction to legal reply probabilities",
        "residualpairedppo":"Paired belief PPO with corrected legal replies",
        "maskedjointcredit":"Joint credit with masked threat features","neuraljointcredit":"Joint credit with neural threat prediction",
        "legaljointcredit":"Joint credit with public legal threat prediction",
        "auxiliarylossonlyppo":"PPO with auxiliary forecast supervision only","forecastinputonlyppo":"PPO with forecast input only",
        "deeppartneradd":"Additive move values from 128 boards",
        "deeppartnerjoint":"Partner-dependent move values from 128 boards",
        "widepartneradd":"Additive move values from 512 boards",
        "widepartnerjoint":"Partner-dependent move values from 512 boards",
        "publicrosterensemble":"Average the opponent forecast over six roster orderings",
        "trainedrosterreplies":"Retrain the public joint reply correction on six roster orderings",
        "canonicalwidejoint":"Six-order forecast with the original partner head",
        "widealignedadd":"Additive action values trained with the deployed forecast",
        "decisionweightedreply":"Opponent forecast weighted by changes in the allied move",
        "terminalresponseandforecast":"Decision-weighted forecast with a terminal-trained allied chooser",
        "publicpairchooser":"Terminal chooser over two public proposals with the frozen forecast",
        "publicpairandforecast":"Terminal chooser over two public proposals with the updated forecast",
        "originalnoprior":"Incumbent shortlist ranked by simulated value",
        "alternateppo":"Two PPO alternatives outside the incumbent shortlist",
        "alternatepponoprior":"Two outside PPO moves ranked by simulated value",
        "returntrainedalternateppo":"Terminal-trained PPO alternatives",
        "returntrainedalternatenoprior":"Terminal-trained PPO alternatives ranked by simulated value",
        "terminalleaflinear":"Leaf evaluator trained on natural terminal score differences",
        "terminalleafbench":"Terminal-trained leaf evaluator with reserve matchup features",
        "riskweightedoutsideppo":"PPO proposals with learned search-world tail weights",
        "executedreturnproposer":"PPO proposer trained on the search winner's terminal return",
        "uniformfinalppo":"Final joint-move PPO trained on uniform turns",
        "targetedfinalppo":"Final joint-move PPO trained on partner-sensitive turns",
        "symmetricoutsideppo":"PPO alternatives averaged over active-slot coordinates",
        "symmetricbattleppo":"All policy proposals averaged over active-slot coordinates",
        "conditionalreservebelief":"PPO search conditioned on the visible opposing leads",
        "matchupbanditppo":"Clipped PPO planner selector at the opening",
        "matchupadvantageridge":"Ridge planner selector at the opening",
        "detachedfinalcritic":"On-policy search PPO with a detached value head",
        "sharedfinalcritic":"On-policy search PPO with a shared actor and critic encoder",
        "opposingslotsppo":"Opponent forecast averaged across active-slot labels",
        "twosidedslotsppo":"Allied PPO and opposing forecast averaged across active-slot labels",
        "cappedjointppo":"Shared PPO with the critic gradient capped at the policy norm",
        "projectedjointppo":"Shared PPO with capped and projected critic gradients",
        "onlypublicfinalppo":"Public-feature correction in the final joint PPO scorer",
        "onlytransformerfinalppo":"Transformer correction in the final joint PPO scorer",
        "statecreditfinalppo":"Joint PPO with cross-fitted state-value credit",
        "publicterminaloverride":"Select between deployed PPO and search using matched terminal outcomes",
        "independentshortlistchoice":"Independently trained proposal and move-choice heads",
        "coupledshortlistchoice":"Jointly trained proposal and move-choice heads",
        "fourjointoutsiders":"Four fixed joint PPO proposals in the search shortlist",
        "sixjointoutsiders":"Six fixed joint PPO proposals in the search shortlist",
        "fourlearnedjointoutsiders":"Four learned joint PPO proposals in the search shortlist",
        "replicatedseparateproposer":"Replicated separately trained joint move proposer",
        "onpolicyoffermassppo":"On-policy PPO over physically distinct search outcomes",
        "onpolicyofferbranchppo":"On-policy PPO with paired terminal search feedback",
        "publicchoicelock":"Joint proposer with public Choice restrictions",
        "publicencoreremaining":"Joint proposer restoring Encore in search",
        "publicbothmovelocks":"Joint proposer restoring Choice and Encore",
        "publicexecutedofferawr":"Regularized improvement from native executed outcomes",
        "deepexecutedofferawr":"Transformer improvement from native executed outcomes",
        "coupledexecutedheads":"Joint proposer and conditional selector trained on executed moves",
        "targetedjointheads":"Coupled heads trained on turns with an interaction",
        "precisetwelvedrawjoint":"Joint heads with twelve terminal draws",
        "precisetwelvedrawproposer":"Twelve-draw proposer with fixed search",
        "partiallearnedspreadprior":"Two learned hidden-stat profiles",
        "learnedtournamentspreadprior":"Four learned hidden-stat profiles",
        "learnedspreadphysics":"Tournament stat profiles in simulation",
        "learnedspreadreply":"Tournament stat profiles in reply prediction",
        "sharedterminalheadwide":"Shared joint heads on 256 positions",
        "sharedterminalheadprecise":"Shared joint heads on 64 positions",
        "partialterminalheadwide":"Shared joint heads with backbone residuals",
        "expandedseparateheads":"Separate expanded-menu heads",
        "expandedproposeronly":"Expanded joint training, proposer alone",
        "expandedchooseronly":"Expanded joint training, chooser alone",
        "expandedjointheads":"Jointly trained expanded-menu heads",
        "expandedseparateproponly":"Replicated separate proposer, unchanged search",
        "publiccriticsmall":"Public move values on archived boards","tokencriticsmall":"Transformer move values on archived boards",
        "publiccriticlarge":"Public move values on expanded data","tokencriticlarge":"Transformer move values on expanded data",
        "stagedjointcredit":"Matched executed-move credit in both directions",
        "physicaljointppo":"Joint PPO clipped on physical orders",
        "latefitjointppo":"Joint PPO trained for decisions after turn two",
        "firstdisagreementheads":"Joint heads fitted on first submitted-move disagreements",
        "firstcredittwoway":"First-disagreement training with two-way execution credit",
        "allordersjoint":"Joint credit over every searched move",
        "jointproposerwithsearch":"Jointly trained proposer with frozen search selection",
        "searchguardedjointheads":"Joint policy heads with search-constrained selection",
        "fallenchallengerproposals":"Selected PPO proposals with restored knockout history",
        "nativefallencounter":"PPO search restoring prior knockouts in native damage",
        "rankfallenpower":"PPO search ranking Last Respects with public KO count",
        "nativeandrankfallen":"PPO search restoring KO-dependent ranking and damage",
        "bootstrappedpairmean":"PPO proposals selected by fitted mean coverage",
        "pessimisticpairvalue":"PPO proposals selected by lower-percentile coverage",
        "tacticaldiverseproposal":"One tactical alternative in the two PPO slots",
        "meanpairproposal":"Two PPO proposals trained on average terminal return",
        "coveredpairproposal":"Two PPO proposals trained on split-draw win coverage",
        "averagenativeoverride":"Average a native-trained joint-order selector",
        "augmentedjointoverride":"Joint-order selector trained under equivalent slot labels",
        "averageaugmentedoverride":"Slot-augmented joint-order training and prediction",
        "alliedfinalorderppo":"Average allied coordinates in the final PPO move choice",
        "symmetricfinalorderppo":"Average allied and opposing coordinates in the final PPO move choice",
        "jointterminaloverride":"Transformer selection between deployed PPO and search",
        "actioncreditfinalppo":"Joint PPO with cross-fitted action-value credit",
        "widealignedjoint":"Partner-dependent action values trained with the deployed forecast",
       "incumbentrollin":"Joint critic trained on incumbent positions",
       "mixedrollin":"Joint critic trained on incumbent and challenger positions",
       "pporeplyprior":"Use the calibrated public PPO prior for opposing moves",
       "replychoiceonly":"Opponent model fitted to observed joint choices",
       "replysearchteacher":"Opponent model fitted to observed choices and champion rankings",
       "learnedreply":"Contextual scorer with learned opponent replies","returngatedreply":"Same scorer with terminal-return reply selection",
       "jointconditional":"Model coordinated opponent moves","jointmarginal":"Average the coordinated model over the first opposing move",
       "tokenunary":"Transformer representation for opposing moves","tokenjoint":"Transformer representation with an opposing move interaction",
       "owndirectadd":"Counterfactual policy gradient for our allied moves","owndirectjoint":"Counterfactual policy gradient with an allied move interaction",
       "modalreply":"Most probable opposing joint order","stratifiedreply":"Stratified joint-order sampling",
       "jointcalibration":"Allied and opposing strengths trained together on full-game reward",
       "crossedally":"Per-Pokémon correction trained on complete counterfactuals",
       "crossedpair":"Same correction plus a learned partner interaction",
       "partnerproposals":"Last two proposals chosen to complete partner combinations",
       "tworeplyplan":"Allied search against the two most probable opposing pairs",
       "crossedreturnactor":"Joint policy optimized directly for counterfactual terminal returns",
       "teacherally":"Allied scorer trained by the informed planner","teacherpair":"Informed planner student with an allied interaction",
       "heuristicmodal":"Modal heuristic on later opposing turns","learnedlatersample":"Learned sampled policy on later opposing turns",
       "learnedlatermodal":"Learned modal policy on later opposing turns",
       "jointclone":"Uniform cloning of archived searched moves","jointiql":"Implicit Q-learning on archived searched moves",
       "additivecredit":"Search correction from separate ally move values","interactioncredit":"Same correction plus a learned partner interaction",
       "marginalteacher":"Transformer trained on partner-pooled terminal returns",
       "jointsearchonly":"Learned shortlist reranking only","jointfallbackonly":"Learned fallback moves only",
       "sampledtransformer":"Transformer trained on sampled-prior positions","visitedtransformer":"Transformer trained on deployed search positions",
       "jointsearchvalue":"Terminal-return correction to the searched joint move",
       "tacticalterminal":"Shared command head trained on terminal returns","tacticaleffects":"Shared command head trained on terminal returns and tactical effects",
       "terminal28":"Terminal-only head at the common scale of 28","trustterminal":"Terminal-only head with a bounded policy update",
       "trusteffects":"Tactical head with a bounded policy update",
       "pooledprior":"Equal mixture of four transformer policies","routedprior":"Terminal-return router over four policies",
       "coverage96":"Joint improvement on 96 distinct matchups","coverage288":"Joint improvement on 288 distinct matchups",
       "pairedreplay":"Extra teaching weight on decisions the terminal returns change",
       "pairedadditive":"Regularized update with additive slot returns",
       "pairedcheap":"Regularized policy improvement with heuristic returns",
       "paireddeployed":"Regularized policy improvement with deployed-policy returns",
       "context":"Contextual joint-command scorer",
       "context4":"Contextual joint-command scorer + PPO, 4k",
       "reply":"Opponent-aware joint-command scorer",
       "deployed":"Search-prior policy optimization","archive":"Archived-return action scorer",
       "search4":"Search-aware PPO, 4k","search16":"Search-aware PPO, 16k","search65":"Search-aware PPO, 65k",
       "grounded0":"Joint action values before PPO","grounded4":"Joint action values + PPO, 4k",
       "grounded16":"Joint action values + PPO, 16k"}

def read(p):return json.loads(p.read_text())

def pct(v):return f"{100*v:.1f}%"

def change(comp):
    low,high=comp["paired_95_ci"]
    return f"{100*comp['weighted_delta']:+.2f} ({100*low:+.2f} to {100*high:+.2f})"

def matrix():
    protocol=read(league.OUT/"protocol.json")
    teams={shift:[[Path(x).stem,Path(protocol["team_b"][(i+shift)%16]).stem]
                  for i,x in enumerate(protocol["team_a"])] for shift in (1,5,9)}
    output={"screen_offset_1":teams[1],"confirmation_offsets":{s:teams[s] for s in (5,9)},
            "seeds":list(league.SEEDS),"both_directions":True,"opponents":list(league.OPPONENTS),
            "weights":read(league.OUT/"weights.json")["weights"],"preview":"native BC for both sides"}
    bank=rectangle.bank()
    output["rectangle_training_labels"]=[{k:r[k] for k in ("index","own","foe","seat","opponent","seed","sim")} for r in bank]
    output["rectangle_ppo_actual_training"]={}
    for arm in ("two","four"):
        for f in sorted((rectangle.OUT/arm/"training").glob("*.json")):
            update=read(f)
            counts=output["rectangle_ppo_actual_training"].setdefault(f"{arm}-{update['seed']}",Counter())
            for episode in update["fixtures"]:
                counts[episode["own"]+" vs "+episode["foe"]+" / "+episode["op"]]+=1
    population=league.ROOT/"results/sketch5-mb-search-policy-ppo/teams.json"
    if population.exists():output["expanded_training_pool"]=read(population)["rosters"]
    for study,folder,field in (("sketch5-mb-search-policy-ppo","updates","episodes"),
                               ("sketch5-mb-model-returns","training","fixtures"),
                               ("sketch5-mb-context-credit","training","fixtures")):
        groups={}
        for file in sorted((league.ROOT/"results"/study/folder).glob("*.json")):
            item=read(file)
            counts=groups.setdefault(str(item["seed"]),Counter())
            for ep in item[field]:counts[ep["own"]+" vs "+ep["foe"]+" / "+ep["op"]]+=1
        output[study+"_ppo_started_episodes_by_ordered_pair"]=groups
    for study,folder in (("sketch5-mb-deployed-policy-search","fitness"),("sketch5-mb-archive-advantage","validation")):
        games=[]
        for file in sorted((league.ROOT/"runs"/study/folder).glob("*-0-*.json")):
            game=read(file)
            games.append({k:game[k] for k in ("own","foe","seed","seat","opponent","sim","lineup","opp_lineup")})
        output[study+"_matched_training_or_selection_fixtures"]=games
    branches=league.ROOT/"results/sketch5-mb-model-returns/data-1024.json"
    if branches.exists():output["joint_value_training_and_validation"]=read(branches)["fixtures"]
    for study,file in (("sketch5-mb-repeatable-credit","signal.json"),("sketch5-mb-context-credit","data.json")):
        p=league.ROOT/"results"/study/file
        if p.exists():output[study+"_ordered_fixtures"]=read(p)["fixtures"]
    probe=league.ROOT/"results/sketch5-mb-continuation-credit/transfer.json"
    if probe.exists():
        output["deployed_continuation_probe"]=[{k:r[k] for k in ("index","seed","sim","own","foe","seat","opponent","lineups","turn","orders")} for r in read(probe)["records"]]
    improved=league.ROOT/"results/sketch5-mb-paired-improvement/data.json"
    if improved.exists():output["paired_return_improvement"]=read(improved)["fixtures"]
    coverage=league.ROOT/"results/sketch5-mb-command-coverage/data.json"
    if coverage.exists():output["distinct_command_training_matchups"]=read(coverage)["matrix"]
    shortlist=league.ROOT/"results/sketch5-mb-shortlist-audit/results.json"
    if shortlist.exists():output["shortlist_diagnostic_fixtures"]=[{k:r[k] for k in ("index","seed","sim","own","foe","seat","opponent","lineups","turn")} for r in read(shortlist)["fixtures"]]
    for study,artifact in (("sketch5-mb-policy-ensemble","training.json"),("sketch5-mb-tactical-effects","data.json")):
        file=league.ROOT/"results"/study/artifact
        if file.exists():output[study+"_fixtures"]=read(file)["fixtures"]
    search_value=league.ROOT/"results/sketch5-mb-joint-search-value/fit.json"
    if search_value.exists():output["joint_search_value_fixtures"]=read(search_value)["fixtures"]
    visits=league.ROOT/"results/sketch5-mb-joint-state-coverage/visits.json"
    if visits.exists():output["deployment_state_comparison"]=[{k:r[k] for k in ("index","sim","seed","own","foe","op","seat","lineup","opp_lineup","panel")} for r in read(visits)["fixtures"]]
    on_policy=league.ROOT/"results/sketch5-mb-on-policy-joint-probe/comparison.json"
    if on_policy.exists():output["matched_on_policy_probes"]=[{k:r[k] for k in ("id","sim","seed","own","foe","op","seat","lineup","opp_lineup","request","turn")} for r in read(on_policy)["fixtures"]]
    visited=league.ROOT/"results/sketch5-mb-visited-transformer/data.json"
    if visited.exists():output["matched_transformer_training_and_validation"]=[{k:r[k] for k in ("index","sim","seed","own","foe","op","seat","lineup","opp_lineup","request","validation")} for r in read(visited)["fixtures"]]
    offline=league.ROOT/"results/sketch5-mb-joint-iql"
    if (offline/"verified.json").exists():
        output["offline_rl_training_and_validation"]={s:dict(file=f"../{offline.name}/data-{s}.json",
            counts=read(offline/f"data-{s}.json")["counts"]) for s in league.SEEDS}
    league.v1.save(OUT/"team-matrices.json",output)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    matrix()
    baseline={m:score("round2-"+m,"screen",list(league.SEEDS)) for m in ("actor","heuristic")}
    results={arm:read(OUT/f"{arm}-screen.json") for arm in NAMES if (OUT/f"{arm}-screen.json").is_file()}
    offline=league.ROOT/"results/sketch5-mb-joint-iql/verified.json"
    if offline.exists():
        for arm,r in read(offline)["screen"].items():
            results[arm]=dict(actor=baseline["actor"],heuristic=r)
    separated=league.ROOT/"results/sketch5-mb-separated-joint-credit/verified.json"
    if separated.exists():
        for arm,r in read(separated).get("screen",{}).items():
            results[arm]=dict(actor=baseline["actor"],heuristic=r)
    marginal=league.ROOT/"results/sketch5-mb-marginal-teacher/verified.json"
    if marginal.exists():
        results["marginalteacher"]=read(marginal)["screen"]
    fallback=league.ROOT/"results/sketch5-mb-joint-fallback/verified.json"
    if fallback.exists():
        for arm,r in read(fallback)["screen"].items():
            results[arm]=dict(actor={},heuristic=r)
    replies=league.ROOT/"results/sketch5-mb-contextual-reply-learning/verified.json"
    if replies.exists():
        for arm,r in read(replies)["screen"].items():
            results[arm]=dict(actor=results["context"]["actor"],heuristic=r)
    joint_replies=league.ROOT/"results/sketch5-mb-joint-response/verified.json"
    if joint_replies.exists():
        for arm,r in read(joint_replies)["candidates"].items():
            results[arm]=dict(actor=results["context"]["actor"],heuristic=r["screen"])
    transformer_replies=league.ROOT/"results/sketch5-mb-transformer-reply/verified.json"
    if transformer_replies.exists():
        for arm,r in read(transformer_replies)["screen"].items():
            results[arm]=dict(actor=results["context"]["actor"],heuristic=r)
    own_replies=league.ROOT/"results/sketch5-mb-own-joint-improvement/verified.json"
    if own_replies.exists():
        for arm,r in read(own_replies)["results"].items():
            results[arm]=dict(actor=results["context"]["actor"],heuristic=r["screen"])
    decode=league.ROOT/"results/sketch5-mb-reply-selection/verified.json"
    if decode.exists():
        arm=read(decode)
        if arm["selected"]:
            results[arm["selected"]]=dict(actor=results["context"]["actor"],heuristic=arm["screen"])
    calibration=league.ROOT/"results/sketch5-mb-joint-policy-calibration/verified.json"
    if calibration.exists() and read(calibration)["screen"]:
        results["jointcalibration"]=dict(actor=results["context"]["actor"],heuristic=read(calibration)["screen"])
    teacher_study=league.ROOT/"results/sketch5-mb-privileged-joint-teacher/verified.json"
    if teacher_study.exists():
        for arm,r in read(teacher_study)["results"].items():
            results[arm]=dict(actor=results["context"]["actor"],heuristic=r["screen"])
    later=league.ROOT/"results/sketch5-mb-joint-continuations/verified.json"
    if later.exists() and read(later)["selected"]:
        z=read(later)
        results[z["selected"]]=dict(actor=results["context"]["actor"],heuristic=z["screen"])
    cross=league.ROOT/"results/sketch5-mb-crossed-allies/verified.json"
    if cross.exists():
        for arm,item in read(cross)["results"].items():
            results[arm]=dict(actor=results["context"]["actor"],heuristic=item["screen"])
    for name,arm in (("partner-proposals","partnerproposals"),("crossed-policy-iteration","crossedreturnactor"),("two-reply-planning","tworeplyplan")):
        path=league.ROOT/"results"/("sketch5-mb-"+name)/"verified.json"
        if path.exists() and read(path)["screen"]:
            results[arm]=dict(actor=results["context"]["actor"],heuristic=read(path)["screen"])
    mixed=league.ROOT/"results/sketch5-mb-mixed-rollin/verified.json"
    prior=league.ROOT/"results/sketch5-mb-ppo-reply-prior/verified.json"
    if mixed.exists():
        for arm,item in read(mixed)["results"].items():
            results[arm]=dict(actor=results["context"]["actor"],heuristic=item["screen"])
    if prior.exists() and read(prior)["screen"]:
        results["pporeplyprior"]=dict(actor=results["context"]["actor"],heuristic=read(prior)["screen"])
    distilled=league.ROOT/"results/sketch5-mb-reply-search-distillation"
    if (distilled/"verified.json").exists() and read(distilled/"verified.json")["screen"]:
        arm=read(distilled/"selection.json")["selected"]
        results[arm]=dict(actor=results["context"]["actor"],heuristic=read(distilled/"verified.json")["screen"])
    for name in ("joint-payoff","replacement-policy","payoff-and-replacement","natural-payoffs","joint-return-gradient","natural-breadth","natural-actor-ppo","learned-horizon","ppo-shortlist","joint-forecast-state","ppo-step-size","confident-joint-correction","belief-action-ppo","residual-reply-ppo","forecast-joint-credit","belief-training-factorial","wide-partner-credit","roster-order-forecast","roster-reply-training","aligned-partner-training","decision-weighted-replies","reply-conditioned-returns","public-proposal-returns","ppo-alternative-moves","terminal-leaf-values","world-risk-ppo","search-aware-proposals","competitive-final-ppo","slot-symmetric-ppo","hidden-reserve-belief","matchup-ppo-router","onpolicy-final-critic","two-sided-slot-symmetry","actor-first-joint-ppo","final-actor-components","joint-actor-replication","action-value-credit","terminal-override","final-order-symmetry","augmented-joint-actor","champion-proposal-coverage","pessimistic-proposals","fallen-allies","fallen-ppo-proposals","coupled-shortlist-choice","joint-proposal-width","search-guided-heads","onpolicy-search-credit","public-move-locks","executed-offer-distillation","coupled-executed-moves","interaction-prioritized-heads","rollout-precision","tournament-spread-belief","spread-factorial","shared-rollout-credit","expanded-joint-selector","expanded-proposer-replication","contextual-move-critic","staged-joint-credit","physical-joint-ppo","late-joint-ppo","first-disagreement","first-joint-credit","full-menu-credit"):
        folder=league.ROOT/"results"/("sketch5-mb-"+name)
        if not (folder/"verified.json").exists():continue
        screen=read(folder/"verified.json")["screen"]
        if screen:
            arm="payoffandreserve" if name=="payoff-and-replacement" else read(folder/"selection.json")["selected"]
            if name=="joint-forecast-state":
                from eval_mb_joint_forecast_state import LABEL
                arm=LABEL[arm]
            if name=="ppo-step-size":arm="scaledpairedppo"
            actor_result=None if name in ("natural-actor-ppo","ppo-shortlist","ppo-step-size","belief-action-ppo","residual-reply-ppo","forecast-joint-credit","belief-training-factorial","wide-partner-credit","roster-order-forecast","roster-reply-training","aligned-partner-training","decision-weighted-replies","reply-conditioned-returns","public-proposal-returns","ppo-alternative-moves","terminal-leaf-values","world-risk-ppo","search-aware-proposals","competitive-final-ppo","slot-symmetric-ppo","hidden-reserve-belief","matchup-ppo-router","onpolicy-final-critic","two-sided-slot-symmetry","actor-first-joint-ppo","final-actor-components","joint-actor-replication","action-value-credit","terminal-override","final-order-symmetry","augmented-joint-actor","champion-proposal-coverage","pessimistic-proposals","fallen-allies","fallen-ppo-proposals","coupled-shortlist-choice","joint-proposal-width","search-guided-heads","onpolicy-search-credit","public-move-locks","executed-offer-distillation","coupled-executed-moves","interaction-prioritized-heads","rollout-precision","tournament-spread-belief","spread-factorial","shared-rollout-credit","expanded-joint-selector","expanded-proposer-replication","contextual-move-critic","staged-joint-credit","physical-joint-ppo","late-joint-ppo","first-disagreement","first-joint-credit","full-menu-credit") else results["context"]["actor"]
            results[arm]=dict(actor=actor_result,heuristic=screen)
    best=max(results,key=lambda arm:results[arm]["heuristic"]["weighted_score"])
    best_score=results[best]["heuristic"]
    best_delta=best_score["against_parent"]
    threshold="The development target is 70%." if best_score["weighted_score"]<.70 else "The separate confirmation determines whether the model met the 70% target."
    text=["# Joint training on the frozen doubles league","",
          f"The best searched development score among these challengers is **{100*best_score['weighted_score']:.2f}%** for {NAMES[best]}. Carol’s round-2 policy scores **{100*baseline['heuristic']['weighted_score']:.2f}%** on the identical games. Their paired difference is {change(best_delta)} percentage points. Selecting the highest score across repeated experiments makes it exploratory. {threshold}","",
          "Every reported development score uses all 640 paired games, from native team preview through the end of battle. A draw scores half a win. All five opponents, their weights, submitted lineups, checkpoint seeds, seats and battle randomness are matched. The searched policy has eight candidates, eight worlds and three turns. The 16 final-reserve rosters are held out.","",
          "Joint training treats a turn as one decision. For instance, Protect plus an attack and a double-target are two distinct legal orders. On a training position we can change the left command, change the right command, or change both, then finish the same battle under matched random draws. A partner interaction appears when changing the left command has a different payoff depending on the right command. A strict reversal is the stronger case where the preferred left command actually switches. The tests below distinguish learning either signal from winning more full games.","",
          "| Challenger | Actor only | With search | Searched difference from round 2, points (paired 95% interval) |",
          "|---|---:|---:|---:|",
          f"| Carol’s round 2 | {pct(baseline['actor']['weighted_score'])} | {pct(baseline['heuristic']['weighted_score'])} | Reference |"]
    for arm,both in results.items():
        a,h=both["actor"],both["heuristic"]
        if a is None or arm in ("reserveleaf","reservereturn","payoffandreserve"):actor_score="Unscored"
        elif arm in ("jointsearchonly","jointfallbackonly"):actor_score="Search ablation"
        elif arm in ("jointclone","jointiql","additivecredit","interactioncredit"):actor_score="Round-2 actor"
        else:actor_score=pct(a["weighted_score"])
        text.append(f"| {NAMES[arm]} | {actor_score} | {pct(h['weighted_score'])} | {change(h['against_parent'])} |")
    controls=league.ROOT/"results/sketch5-mb-joint-policy-trust/verified.json"
    pilot=league.ROOT/"results/sketch5-mb-on-policy-joint-probe/comparison.json"
    learners=league.ROOT/"results/sketch5-mb-joint-root-transfer/transfer.json"
    if all(p.exists() for p in (controls,pilot,learners)):
        c=read(controls)["paired_controls"]
        t=read(pilot)["metrics"]["searched_roots"]
        l=read(learners)["metrics"]["searched_student"]
        text+=["","## Why we trained on positions reached by search","",
            f"Reducing the terminal-only head’s multiplier from 52 to 28 changed its full-game searched score by {change(c['terminal28-vs-tacticalterminal']['heuristic'])} points with identical fitted weights. At a common multiplier, the tactical auxiliary losses changed the score by {change(c['tacticaleffects-vs-terminal28']['heuristic'])} points. With both heads subject to the same conservative probability bounds, the change was {change(c['trusteffects-vs-trustterminal']['heuristic'])} points. The original comparison confounded the training objective with how strongly the fitted values changed the policy.",
            "",f"Selecting a joint command on three terminal draws and scoring on three independent draws gained {100*t['gain']:.2f} branch-win points at boards reached by deployed play. The small student fitted with both test rosters excluded recovered {100*l['estimate']:+.2f} points. This motivated the matched transformer comparison using eight candidate orders at positions reached by sampling or by deployed search. [Matched policy controls](../sketch5-mb-joint-policy-trust/verified.json) · [Cross-roster student transfer](../sketch5-mb-joint-root-transfer/transfer.json)"]
    text+=["","The uncertainty intervals resample roster pairings, conditional on these four trained seeds. The 640-game panel is used repeatedly during development. A searched score of at least 70% triggers a separate confirmation on 1,280 games with new pairings of the same 32 development rosters. A claim of meeting the target uses the fresh-pair score separately.",
           "","## Learning whether a move works with its partner","",
           "Both challengers start at the same parent and use clipped PPO to train the final actor and critic transformer blocks, output heads and rank-24 command-pair scorer. Each of 473 training positions contributes eight terminal simulations to each arm. The two-command model sees four draws for each of two alternatives under one partner command. The four-command model sees two draws in each of four cells. It learns both preferences and a regression target for the change in preference across partner commands. That tests the whole feedback scheme, including the extra regression term.",""]
    matched=OUT/"four-vs-two-screen.json"
    if matched.is_file():
        value=read(matched)
        text+=[f"Four-command minus two-command feedback was **{change(value['heuristic'])} percentage points** with search and **{change(value['actor'])}** playing directly.",""]
    signal=rectangle.OUT/"signal.json"
    if signal.is_file():
        c=read(signal)["counts"]
        text+=[f"Of {c['positions']} training positions, {c['empirical_reversal']} showed a reversal on the mean of two draws. In {c['same_nonzero_reversal_both_draws']} positions, both draws independently showed the same strict reversal. At {c['four_identical_by_draw']} positions all four commands had identical outcomes within each draw.",""]
    for update in (1,4,8):
        file=rectangle.OUT/f"coordination-{update}.json"
        if file.is_file():
            r=read(file)
            if update==1:text += [f"On {r['eligible']} independent-of-training probe positions, {r['replicated_same_reversal']}/{r['initial_reversals']} originally observed reversals repeated in the same direction with eight new continuation draws per cell. All replays begin from each position’s original simulator world. These are fresh continuation choices on the same positions. Some share training rosters. The full-game league uses separate rosters.","",
             "| PPO decisions | Policy | Correct conditional rankings | Both moves ranked correctly on repeat-sample reversals |","|---:|---|---:|---:|"]
            for arm,nums in r["counts"].items():
                text.append(f"| {r['decisions']} | {arm} | {nums['correct_conditional']}/{r['strict_conditional_comparisons']} | {nums['correct_on_repeat_reversals']}/{r['new_reversals']} |")
    if results:
        text+=["","## Frozen opponents","","| Policy with search | "+" | ".join(league.OPPONENTS)+" |","|---|"+"---:|"*len(league.OPPONENTS)]
        for name,val in [("Carol’s round 2",baseline),*((NAMES[k],v) for k,v in results.items())]:
            text.append("| "+name+" | "+" | ".join(pct(val["heuristic"]["per_opponent"][op]["score"]) for op in league.OPPONENTS)+" |")
        if "context" in results:
            per=results["context"]["heuristic"]["per_opponent"]
            weights=read(league.OUT/"weights.json")["weights"]
            other=sum(weights[o]*per[o]["score"] for o in league.OPPONENTS if o not in league.OLD)
            remaining=sum(weights[o] for o in league.OLD)
            target=math.ceil(256*(.70-other)/remaining)
            earned=sum(per[o]["wins"] for o in league.OLD)
            text+=["",f"The contextual scorer won {earned}/256 against the two archived champions. Holding its results against the other three opponents fixed, {target} outright champion wins would reach 70% on this panel, a gain of {target-earned} wins."]
    for before,after in (("grounded0","grounded4"),("context","context4"),("context","reply"),("search4","search16"),
                         ("context","pairedcheap"),("context","paireddeployed"),("pairedcheap","paireddeployed"),("paireddeployed","pairedadditive"),
                         ("coverage96","coverage288"),("pooledprior","routedprior"),("tacticalterminal","tacticaleffects"),
                         ("terminal28","tacticaleffects"),("trustterminal","trusteffects"),("tacticaleffects","trusteffects"),
                         ("sampledtransformer","visitedtransformer")):
        if before in results and after in results:
            changes={m:compare(f"mb70-{before}-{m}",f"mb70-{after}-{m}","screen",list(league.SEEDS)) for m in ("actor","heuristic")}
            league.v1.save(OUT/f"{after}-vs-{before}.json",changes)
            text+=["",f"{NAMES[after]} versus {NAMES[before]} changed the searched score by {change(changes['heuristic'])} points and the actor score by {change(changes['actor'])}."]
    diagnostics=league.ROOT/"results/sketch5-mb-model-returns/branch-validation.json"
    if diagnostics.is_file():
        v=read(diagnostics)
        text+=["","## Checking the broader joint-action training signal","",
               f"On {v['positions']} positions from {v['fixtures']} reserved training-validation fixtures, picking a command from two independent continuation draws and scoring it on a third changed branch win score by {100*v['metrics']['simulator_splits_vs_parent']['estimate']:+.2f} points relative to the parent choice. The fitted scorer’s selected actions changed it by {100*v['metrics']['warmstart_vs_parent']['estimate']:+.2f} points. These are branch scores under a heuristic continuation, before on-policy PPO. Epoch selection used these validation rosters.",
               "","[Branch validation, intervals and ordered rosters](../sketch5-mb-model-returns/branch-validation.json)"]
    repeat=league.ROOT/"results/sketch5-mb-repeatable-credit"
    if (repeat/"allocation.json").is_file():
        sample=read(repeat/"signal.json")["splits"]["12"]
        a=read(repeat/"allocation.json")
        effect=a["vs_parent"]["uniform12"]
        low,high=effect["fixture_bootstrap_95"]
        text+=["","## Which teaching signal reproduced?","",
               f"Across {a['complete_positions']} complete four-command positions, selecting the highest-scoring command on 12 draws and evaluating it on 12 independent draws gained {100*effect['delta']:.2f} branch-win points over the parent’s pick (95% fixture interval {100*low:.2f} to {100*high:.2f}). When testing exact reversals, {sample['same_reversal']}/{sample['early_reversals']} reversed in the same direction on the second draw set. A whole-command ranking offered a more reproducible training target than an exact reversal in this bank. The simulator continued with a heuristic following the actual opponent’s first command.",
               "","[Draw allocations and estimates](../sketch5-mb-repeatable-credit/allocation.json) · [Exact opponent mix and protocol deviation](../sketch5-mb-repeatable-credit/sampling.md)"]
    control=league.ROOT/"results/sketch5-mb-model-returns/control-variate.json"
    if control.is_file():
        r=read(control)["all"]
        text+=["",f"The branch scorer’s centered predictions correlated {r['pearson']:.3f} with sampled PPO advantages over {r['decisions']:,} on-policy decisions. A coefficient fitted on alternate shards changed advantage variance by {100*-r['advantage_variance_reduction']:+.3f}%. A useful auxiliary critic would need to predict more of the variation in actual on-policy returns. [Control-variate diagnostic](../sketch5-mb-model-returns/control-variate.json)"]
    op=league.ROOT/"results/sketch5-mb-reply-credit"
    if (op/"screen-decision.json").exists():
        vals=[read(op/f"fit-{s}.json") for s in league.SEEDS]
        rates=[v["epochs"][-1]["accuracy"] for v in vals]
        r=read(op/"screen-decision.json")
        text+=["","## Anticipating the other two commands","",
               f"On {vals[0]['heldback']} held-back simultaneous requests from {vals[0]['heldback_fixtures']} training-validation fixtures, four public-state reply heads classified opposing commands with {pct(min(rates))} to {pct(max(rates))} accuracy versus {pct(vals[0]['reference_accuracy'])} for per-slot frequencies. The conditionally adjusted pair scorer changed the validation branch-win score by {100*r['mean_branch_win_gain']:+.3f} points. League qualification on the predeclared rule was {r['advance']}. [Held-back response validation and screening decision](../sketch5-mb-reply-credit/screen-decision.json)"]
    wide=league.ROOT/"results/sketch5-mb-wide-teacher/teacher.json"
    if wide.exists():
        w=read(wide)
        text+=["","## Testing a wider teacher on training rosters","",
               f"Eight candidates scored {pct(w['parent'])} and 24 scored {pct(w['wide'])} across 144 matched training games per arm, with eight belief samples and three simulated turns in both. The paired difference was {100*w['delta']:+.2f} points ({100*w['paired_95'][0]:+.2f} to {100*w['paired_95'][1]:+.2f}). The wider teacher chose outside the initial eight on {w['outside_eight']}/{w['searched']} searched turns. [Full training matchups and teacher comparison](../sketch5-mb-wide-teacher/teacher.json)"]
    retained=league.ROOT/"results/sketch5-mb-context-credit/ppo-retention.json"
    if retained.exists():
        r=read(retained);changed=[s["rollout_top1_changed"] for s in r["per_seed"]]
        text+=["","## What terminal PPO changed","",
               f"Over {r['heldout_roots']} held-out four-command positions, replacing the pretrained command scorer and encoder with their PPO versions while holding the fixture prior fixed changed the heuristic-continuation win score by {100*r['branch_gain_after_minus_before']:+.2f} points. The paired interval was {100*r['paired_fixture_95'][0]:+.2f} to {100*r['paired_fixture_95'][1]:+.2f}. Over 256 sampled on-policy decisions per seed, the full actor’s first choice changed on {pct(min(changed))} to {pct(max(changed))}. Warm-start epoch selection used these validation rosters. [Scorer retention and full-policy changes](../sketch5-mb-context-credit/ppo-retention.json)"]
    transfer=league.ROOT/"results/sketch5-mb-continuation-credit/transfer.json"
    if transfer.exists():
        r=read(transfer);cheap=r["cheap_teacher"];full=r["authentic_split"]
        text+=["","## Do training rollouts favor moves that win under deployed play?","",
               f"From {r['fixtures']} training-roster boards, four joint orders each received six matched terminal games with Carol’s search playing our subsequent turns and the frozen opponent playing throughout ({r['terminal_games']:,} finishes). Selecting the order with the best cheap return and measuring it against the original actor choice under deployed play changed win score by {100*cheap['mean']:+.2f} points (paired 95% interval {100*cheap['paired_95'][0]:+.2f} to {100*cheap['paired_95'][1]:+.2f}). Selecting with three deployed draws and measuring on three independent draws, reversing the split and averaging, changed win score by {100*full['mean']:+.2f} points ({100*full['paired_95'][0]:+.2f} to {100*full['paired_95'][1]:+.2f}). The within-position correlation between the two estimates was {r['centered_correlation']:.2f}. Both figures describe branch decisions on training rosters. [Orders, lineups, draws and per-opponent results](../sketch5-mb-continuation-credit/transfer.json)"]
    reference=league.ROOT/"results/sketch5-mb-search-action-reference/reference.json"
    if reference.exists():
        sr=read(reference);base=sr["metrics"]["deployed_four_vs_search"];incl=sr["metrics"]["deployed_four_plus_search_vs_search"]
        text+=["","## Compare with the command search would actually play","",
               f"The parent’s searched order was among the four training actions on {sr['contained']}/40 boards. Against this deployed reference, selecting among the four orders with three terminal draws and scoring on the other three changed branch win score by {100*base['gain']:+.2f} points (paired interval {100*base['paired_95'][0]:+.2f} to {100*base['paired_95'][1]:+.2f}). Including the parent’s searched order as an available fallback gave {100*incl['gain']:+.2f} points ({100*incl['paired_95'][0]:+.2f} to {100*incl['paired_95'][1]:+.2f}). [Matched searched commands and terminal outcomes](../sketch5-mb-search-action-reference/reference.json)"]
    interactions=league.ROOT/"results/sketch5-mb-continuation-credit/additive-vs-joint.json"
    if interactions.exists():
        s=read(interactions);cheap=s["cheap_heuristic"];real=s["deployed"]
        effect=lambda r:r["effects"]["joint_vs_additive"]
        def describe(r):
            x=effect(r)
            return f"{100*x['mean']:+.2f} points ({100*x['paired_95'][0]:+.2f} to {100*x['paired_95'][1]:+.2f})"
        text+=["","## How much comes from coordination?","",
               f"Using the same four measured command pairs, an additive estimate averages each slot’s results over both possible partner orders. It then combines the two choices. A joint estimate picks the best complete pair. Both were scored on independent draws. The joint estimate’s gain over the additive estimate was {describe(cheap)} on {cheap['positions']} boards with heuristic continuations and {describe(real)} on {real['positions']} boards with deployed continuations. The two estimates picked different orders on {pct(real['fraction_selections_different'])} of the deployed draw splits. [Full paired analysis and selection rules](../sketch5-mb-continuation-credit/additive-vs-joint.json)"]
        example=interactions.parent/"examples.json"
        if example.exists() and "both_halves_favor_same_change" in read(example)["examples"]:
            text+=["","In one turn-three position with MB149 versus MB99, Mega Floette’s Dazzling Gleam and Basculegion’s Protect went 0/6. Keeping Floette’s command and targeting Corviknight with Last Respects went 6/6. Last Respects also went 6/6 without Mega Evolution. This illustrates an improvement explained by changing one Pokémon’s command. The case was selected after seeing the returns. [All four orders and selection rule](../sketch5-mb-continuation-credit/examples.json)"]
    qualified=league.ROOT/"results/sketch5-mb-paired-improvement/screen-decision.json"
    if qualified.exists():
        q=read(qualified)
        text+=["","## Updating the policy directly from matched outcomes","",
               "The learner reweights four feasible orders from the same board by their matched win scores, then trains the final actor block and contextual command head with a penalty for deviating from its original policy over all legal orders. The heuristic-return and deployed-return arms share their fixture bank, four draws per order, starting weights, optimizer and compute schedule. [Locked protocol](../sketch5-mb-paired-improvement/protocol.md)"]
        for arm,row in q.get("arms",{}).items():
            text+=[f"On 48 validation boards the {NAMES[arm].lower()} arm changed {row['mean_changed']:.1f} selected orders on average and gained {100*row['gain']:+.2f} deployed-branch win points (paired 95% interval {100*row['paired_95'][0]:+.2f} to {100*row['paired_95'][1]:+.2f})."]
        outcome="met" if q["advance"] else "fell short of"
        text+=[f"The challengers {outcome} the prespecified threshold for full-game screening. [Decision and estimates](../sketch5-mb-paired-improvement/screen-decision.json)"]
    factored=qualified.parent/"additive-decision.json"
    if factored.exists() and "vs_full" in read(factored):
        a=read(factored);effect=a["vs_full"]
        text+=["",f"Removing the labels’ interaction term while training the otherwise identical transformer changed the validation score by {100*effect['gain']:+.2f} points versus learning whole-command returns (paired 95% interval {100*effect['paired_95'][0]:+.2f} to {100*effect['paired_95'][1]:+.2f}). [Companion ablation](../sketch5-mb-paired-improvement/additive-decision.json)"]
    opportunity=qualified.parent/"teacher-opportunity.json"
    if opportunity.exists():
        t=read(opportunity);seeds=t["training_target_recovery"]
        expected=sum(r["teacher_changed"] for r in seeds)
        recovered=sum(r["learner_agreed_with_changed_teacher"] for r in seeds)
        signal=t["heldout_teacher"]["4"]
        text+=["","## Did the transformer learn the teacher’s corrections?","",
               f"Across {t['heldout']} separate validation positions and four seeds, the terminal teacher preferred a different command on {expected} seed–position pairs. Whole-command training reproduced {recovered} of those corrections. The teacher itself chose on two draws and gained {100*signal['gain']:+.2f} branch-win points on the other two (paired interval {100*signal['paired_95'][0]:+.2f} to {100*signal['paired_95'][1]:+.2f}) versus the starting contextual policy. This distinguishes repeated simulator evidence from the network’s ability to use it on unfamiliar rosters. [Teacher and learner choices](../sketch5-mb-paired-improvement/teacher-opportunity.json)"]
    replay=league.ROOT/"results/sketch5-mb-credit-replay/decision.json"
    if replay.exists():
        r=read(replay)
        text+=["",f"Giving equal total teaching weight to changed and retained choices within each opponent recovered {r['recovered']}/{r['disagreements']} requested corrections. It changed {r['changed']:.1f} of 48 validation choices per seed and moved deployed branch-win score by {100*r['gain']:+.2f} points ({100*r['paired_95'][0]:+.2f} to {100*r['paired_95'][1]:+.2f}). This follow-up reused the diagnostic validation panel. [Replay-weighted result](../sketch5-mb-credit-replay/decision.json)"]
        recovery=replay.parent/"fit-recovery.json"
        if recovery.exists():
            x=read(recovery);a=x["paireddeployed"]["fit"];b=x["pairedreplay"]["fit"];v=x["paireddeployed"]["validation"]
            text+=["",f"On fitting positions, the ordinary update learned {a['recovered']}/{a['requested']} requested changes and the reweighted update learned {b['recovered']}/{b['requested']}. The exact tabular optimum after including the whole-policy KL still asks for {v['original_objective_changes']} different choices on the validation panel; the ordinary transformer reproduced {v['matched_original_objective_changes']} of them. [Fit versus held-out transfer](../sketch5-mb-credit-replay/fit-recovery.json)"]
    covered=league.ROOT/"results/sketch5-mb-command-coverage/decision.json"
    if covered.exists():
        cv=read(covered)
        text+=["","## Does broader coverage help at fixed update count?","",
               "The two transformers saw 96 or 288 unique fitting matchups and received exactly 192 optimizer updates. Both used a quarter of positions with repeatable training-rollout improvements and the same 40 new validation matchups."]
        for name,row in cv["arms"].items():
            text+=[f"{NAMES[name]} recovered {row['recovered']}/{row['requested']} fresh teacher corrections and changed branch win score by {100*row['gain']:+.2f} points ({100*row['paired_95'][0]:+.2f} to {100*row['paired_95'][1]:+.2f})."]
        text+=["[Coverage experiment and promotion decision](../sketch5-mb-command-coverage/decision.json)"]
    if "routedprior" in results and "pooledprior" in results:
        pool=results["pooledprior"]["heuristic"]
        route=results["routedprior"]["heuristic"]
        text+=["","## Does combining four transformer policies help?","",
            "The equal mixture averages the four archived round-2 distributions over legal joint commands. A second challenger learns four mixing weights from public battle features and disagreement between the policies. Its loss uses matched terminal continuations from 384 training positions. Both mixtures use four transformer passes to propose commands, then run the same eight-candidate search as the individual policy.",
            "",f"Median time per searched decision on these runs was {1000*baseline['heuristic']['median_candidate_decision_s']:.0f} ms for the original, {1000*pool['median_candidate_decision_s']:.0f} ms for the equal mixture and {1000*route['median_candidate_decision_s']:.0f} ms for the router. Sketch5 carried concurrent jobs during measurement. [Router training and team pairs](../sketch5-mb-policy-ensemble/training.json)"]
    shortlist=league.ROOT/"results/sketch5-mb-shortlist-audit/results.json"
    if shortlist.exists():
        s=read(shortlist)
        within=s["metrics"]["within_search_vs_parent"]
        extra=s["metrics"]["expanded_minus_within"]
        text+=["","## Is a stronger joint move already inside the search shortlist?","",
               f"On 40 saved positions, a diagnostic teacher picked among the parent's actual proposals using three terminal draws and was scored on three independent draws, then the halves were swapped. Reselecting within the original shortlist moved branch win score by {100*within['gain']:+.2f} points (paired 95% interval {100*within['paired_95'][0]:+.2f} to {100*within['paired_95'][1]:+.2f}). Adding the experimental four orders to that shortlist moved it by another {100*extra['gain']:+.2f} points ({100*extra['paired_95'][0]:+.2f} to {100*extra['paired_95'][1]:+.2f}).",
               "",f"The original shortlist contained {s['four_in_shortlist']}/160 orders labeled by the earlier training design. The experiment uses {s['terminal_games']:,} matched finishes, including {s['fresh_finishes']:,} additional battles. The teacher sees the simulator only for this training-roster diagnostic. [Orders, draws and exact team pairs](../sketch5-mb-shortlist-audit/results.json)"]
    tactical=league.ROOT/"results/sketch5-mb-tactical-effects"
    correction=league.ROOT/"results/sketch5-mb-joint-search-value"
    if (correction/"fit.json").exists():
        s=read(correction/"fit.json")
        v=s["validation"]
        text+=["","## Train the final choice among the eight joint moves","",
            f"A ridge regression learned a correction to the search scores using public move features and the variation in the three-turn forecasts across eight worlds. Training had {s['usable']['fit']}/384 positions with at least two measured commands inside the original shortlist. The scale selected on the first 48 validation positions was {s['scale']:g}. On the separate 40 matchups, choosing among measured proposals changed {v['changed_per_model']:.1f} actions per model and moved branch score by {100*v['score_change']:+.2f} points (paired 95% interval {100*v['paired_95'][0]:+.2f} to {100*v['paired_95'][1]:+.2f}). [Fit, exact fixtures and matched held-out returns](../sketch5-mb-joint-search-value/fit.json)"]
        if (correction/"diagnostic.json").exists():
            d=read(correction/"diagnostic.json")
            text+=[f"With all shortlisted moves measured on the 40 original training-roster diagnostic positions, the change versus the actual search choice was {100*d['score_change']:+.2f} points ({100*d['paired_95'][0]:+.2f} to {100*d['paired_95'][1]:+.2f}). [Full-shortlist terminal diagnostic](../sketch5-mb-joint-search-value/diagnostic.json)"]
    if (tactical/"verified.json").exists():
        study=read(tactical/"verified.json")
        data=read(tactical/"data.json")
        text+=["","## Can the actor learn the effects of a pair of moves?","",
              f"A shared per-Pokémon encoder scores legal command pairs alongside the original transformer. Both challengers learned from {study['training_positions']:,} fitting positions, including terminal wins with heuristic continuations and with both deployed players continuing the battle. One head also predicted near-term HP and survivor margins and learned how the payoff of changing one ally’s command depends on its partner’s choice. The original transformer and search leaf stayed frozen.",
              "This stage used fitted action values on saved positions. The shared encoder maps 41 features per ally through 64 and 48 hidden units. The joint head takes the sum and elementwise product of both embeddings plus 38 joint features, then passes them through 96 and 64 hidden units. The two training arms used identical fixture bootstraps and optimizer schedules. The tactical arm changes two auxiliary targets together, so the comparison measures their combined effect.",
              "",f"Of {data['refined']} positions selected for a possible reversal, {data['replicated']} repeated a reversal in the same direction on independent draws under heuristic continuations. Each board received 24 fresh draws per order. The separate 40-position test uses deployed continuations."]
        for arm,r in study["diagnostics"].items():
            text+=[f"The {NAMES[arm].lower()} changed {r['changed_per_seed']:.1f} of 40 actions per seed and moved branch win score by {100*r['gain']:+.2f} points (paired 95% interval {100*r['paired_95'][0]:+.2f} to {100*r['paired_95'][1]:+.2f}). On validated partner reversals it got both rankings right in {r['learner_got_both']}/{r['replicated_slot_reversals']} held-out slot cases, versus {r['parent_got_both']} for the original policy."]
        text+=["[Training protocol](../sketch5-mb-tactical-effects/protocol.md) · [Paired branch and full-game checks](../sketch5-mb-tactical-effects/verified.json)"]
        if (tactical/"examples.json").exists():
            e=read(tactical/"examples.json")
            count=e["counts"]
            text+=[f"Of the {count.get('replicated_slot_reversals',0)} held-out slot cases that repeated on the pooled fresh draws, {count.get('also_repeated_in_both_fresh_halves',0)} repeated in each independent half. [Selected game examples, move targets and draw outcomes](../sketch5-mb-tactical-effects/examples.json)"]
        if (tactical/"prediction.json").exists():
            p=read(tactical/"prediction.json")["tacticaleffects"]["mean_across_models"]["all_validation"]
            text+=[f"On unseen rosters the tactical head correctly ranked {pct(p['first_margin']['ranking_on_strict_pairs'])} of strict comparisons for the immediate margin, {pct(p['third_margin']['ranking_on_strict_pairs'])} for the three-turn margin, and {pct(p['deployed_terminal']['ranking_on_strict_pairs'])} for terminal wins with deployed continuations. These figures average within a position, then over positions with an observed difference and four fitted models. Margins were measured on {p['first_margin']['boards']} positions and deployed terminal returns on {p['deployed_terminal']['boards']}. [Prediction accuracy by target and seed](../sketch5-mb-tactical-effects/prediction.json)"]
        if (tactical/"label-noise.json").exists():
            n=read(tactical/"label-noise.json")["validation40"]
            ranking=n["rankings"]
            text+=[f"On the separate 40-matchup panel, two deployed draws ranked orders correctly on {pct(ranking['independent_two_draw_teacher'])} of strict comparisons against the other two draws. The tactical head scored {pct(ranking['tacticaleffects'])} on those same comparisons. The paired difference was {100*n['teacher_minus_effects']:+.2f} points ({100*n['paired_95'][0]:+.2f} to {100*n['paired_95'][1]:+.2f}). {sum(n['with_strict_comparisons'].values())} positions supplied a strict comparison. [Independent draw comparison](../sketch5-mb-tactical-effects/label-noise.json)"]
    for arm in results:
        f=OUT/f"{arm}-confirmation.json"
        if f.is_file():
            result=read(f)
            text+=["",f"Fresh pairings for {NAMES[arm]} scored {pct(result['weighted_score'])} in {result['games']} games. The paired change from the parent was {change(result['against_parent'])} points."]
    trust=league.ROOT/"results/sketch5-mb-joint-policy-trust/trust.json"
    if trust.exists():
        x=read(trust)["results"]
        text+=["","## Compare both training objectives at the same policy update size","","Both heads use identical original checkpoints in this follow-up. The first comparison applies the same multiplier of 28. The second comparison limits each update to 0.05 nats of KL divergence from the parent's distribution over all legal orders, with at most 2 units of change in any pairwise log odds. This keeps the same search budget. It is an exploratory follow-up to the independently tuned arms.",
               "", "| Head and rule | Mean KL on 88 boards | Greedy commands changed across 352 seed–position pairs |","|---|---:|---:|"]
        for arm in ("tacticalterminal","tacticaleffects"):
            for rule in ("tuned","same28","bounded"):
                v=x[arm+"-"+rule]
                text.append(f"| {NAMES[arm]} ({rule}) | {v['mean_kl']:.3f} | {v['changed']} |")
        text+=["","[Trust limits, exact positions and measured distributions](../sketch5-mb-joint-policy-trust/trust.json)"]
    visits=league.ROOT/"results/sketch5-mb-joint-state-coverage/visits.json"
    if visits.exists():
        x=read(visits)["stats"]["all"]
        text+=["","## Does the deployed actor reach the positions used for training?","",
               f"From the same preview, simulator seed and seat on all {x['positions']} labeled fixtures, the deployed parent reached the exact saved observation on {x['same_obs']} and fielded the same four active Pokémon in the same slots on {x['same_active']}. In {x['ended']} fixtures the deployed battle had already ended by that decision number. Across {x['total_original_orders']:,} labeled orders, {x['still_legal']:,} could be issued with the same four active Pokémon. The original trajectories sampled the parent’s action prior at temperature 1.5. Their subsequent forced branches used actual deployed players. This comparison measures the difference in positions visited before the intervention. [Exact paired visits, commands and lineups](../sketch5-mb-joint-state-coverage/visits.json)"]
    on_policy=league.ROOT/"results/sketch5-mb-on-policy-joint-probe/comparison.json"
    if on_policy.exists():
        v=read(on_policy)
        text+=["","## Can terminal rollouts teach joint decisions along deployed trajectories?","",
               f"The same 40 training fixtures and six matched draws were used on two paths from native preview. One path sampled the archived action prior and one used Carol’s actual search. At each root the diagnostic teacher chose among four existing proposals, with the original searched action first. A complete two-by-two set anchored on that action was available on {v['searched_rectangles']}/40 searched trajectories and {v['sampled_rectangles']}/40 sampled trajectories. The new path required {v['new_terminal_games']} full terminal battles."]
        for label,key in (("Searched trajectories","searched_roots"),("Sampled trajectories","sampled_roots"),("Paired difference","difference")):
            measure=v["metrics"][key]
            text+=[f"{label} gave {measure['gain']*100:+.2f} points (paired 95% interval {100*measure['paired_95'][0]:+.2f} to {100*measure['paired_95'][1]:+.2f})."]
        text+=["[Exact positions, four orders, lineups and terminal outcomes](../sketch5-mb-on-policy-joint-probe/comparison.json)"]
    transfer=league.ROOT/"results/sketch5-mb-joint-root-transfer/transfer.json"
    if transfer.exists():
        s=read(transfer)
        text+=["","## Does a student recover that opportunity on different rosters?","",
               "For each of the 40 searched test positions, two students were fitted on the same other fixtures after excluding every game containing either tested tournament roster. One learned from sampled positions and the other from positions reached by deployed search. The four bootstraps, original eight-command search features and 0.25 update multiplier were matched. Both students chose from the same four measured orders at the searched test position."]
        for key,name in (("sampled_student","Sampled-position student"),("searched_student","Deployed-position student"),("paired_difference","Deployed minus sampled")):
            m=s["metrics"][key]
            text+=[f"{name} changed held-out branch win score by {100*m['estimate']:+.2f} points (paired 95% interval {100*m['paired_95'][0]:+.2f} to {100*m['paired_95'][1]:+.2f})."]
        text+=["[Fixture exclusions, student decisions and paired outcomes](../sketch5-mb-joint-root-transfer/transfer.json)"]
    visited=league.ROOT/"results/sketch5-mb-visited-transformer/verified.json"
    if visited.exists():
        m=read(visited)
        c=m["training_data"]
        text+=["","## Fine-tune the transformer where the search policy actually plays","",
            f"Both arms use the same 192 fitting fixtures, 40 roster-disjoint validation fixtures, four terminal draws per candidate and 16 epochs. They fine-tune the final actor transformer block and a joint-command head. In direct play it uses allied Pokémon, their moves and targets. In search it also uses forecasts from the same eight proposals, eight worlds and three turns. Each update is limited to 0.05 nats and 2 units of pairwise log odds. In total {c['total']:,} outcome entries used {c['new_terminal_games']:,} new terminal simulations, {c['archived']:,} previously measured labels and {c['shared_across_paths']:,} duplicates on identical trajectories."]
        for source,condition in (("searched","On positions reached by deployed search"),("sampled","On positions reached by sampling")):
            x=m["branch_comparison"][source]
            a,b,d=[x[k] for k in ("sampledtransformer","visitedtransformer","difference")]
            text+=[f"{condition}, branch win score changed by {100*a['estimate']:+.2f} points for the sampled-position transformer and {100*b['estimate']:+.2f} for the deployed-position transformer. Their paired difference was {100*d['estimate']:+.2f} points ({100*d['paired_95'][0]:+.2f} to {100*d['paired_95'][1]:+.2f})."]
        text+=["[Locked procedure](../sketch5-mb-visited-transformer/protocol.md) · [Verified full games and paired branch results](../sketch5-mb-visited-transformer/verified.json)"]
        directory=visited.parent
        if (directory/"interaction-transfer.json").exists() and (directory/"teacher.json").exists():
            z=read(directory/"interaction-transfer.json"); x=z["metrics"]["searched"]; cells=z["counts"]["validation_searched"]
            teacher=read(directory/"teacher.json")["metrics"]["searched_all"]
            d=x["unrestricted_minus_additive"]
            text+=["",f"On {cells['positions_with_rectangles']}/40 held-out searched boards the shortlist contained all four combinations of two moves per ally. Selecting from all eight commands using two terminal draws and scoring on the other two gained {100*teacher['estimate']:+.2f} branch-win points versus the parent ({100*teacher['paired_95'][0]:+.2f} to {100*teacher['paired_95'][1]:+.2f}). Compared with first fitting separate, additive move scores for each ally on the same two draws, the unrestricted joint ranking gained {100*d['estimate']:+.2f} points ({100*d['paired_95'][0]:+.2f} to {100*d['paired_95'][1]:+.2f}). All six splits contribute equally, with uncertainty over matchup positions.",
                  "[Cross-draw teacher decisions](../sketch5-mb-visited-transformer/teacher.json) · [Additive and joint choices](../sketch5-mb-visited-transformer/interaction-transfer.json)"]
    if separated.exists():
        separated_result=read(separated)
        v=separated_result["summary"]["validation"]["metrics"]
        a,j,d=[v[k] for k in ("additivecredit","interactioncredit","interaction_minus_additive")]
        decision="Both advanced to full games." if separated_result["promote_both"] else "Neither met the prespecified branch threshold for full games."
        text+=["","## What does a learned interaction between allies add?","",
               "Both variants use the same earlier contextual move embeddings and the same correction expressible as one score per ally. The second model also fits the part of measured advantage that requires knowing both commands together. This part is identifiable only when the shortlist contains a cycle of command combinations. Both share the same maximum update and scale at every decision.",
               f"Across the same 40 held-out positions reached by deployed search, separate ally scores changed branch win score by {100*a['estimate']:+.2f} points versus Carol. Including the learned interaction changed it by {100*j['estimate']:+.2f} points versus Carol. The paired effect of the interaction was {100*d['estimate']:+.2f} points ({100*d['paired_95'][0]:+.2f} to {100*d['paired_95'][1]:+.2f}). {decision}",
               "[Matched additive and joint predictions, fixtures and criterion](../sketch5-mb-separated-joint-credit/validation.json)"]
    if marginal.exists():
        r=read(marginal)
        d=r["screen"]["heuristic"]["against_raw"]
        text+=["","## Train on the pooled per-ally return estimate","",
               "On the same 192 deployed-play fitting matchups, a third copy of the transformer used the per-position additive estimates of terminal return as its teaching targets. All eight raw outcomes per decision remained available for evaluation. The training architecture, seeds, epochs, optimizer order and deployment bounds match the original joint-return transformer.",
               f"Changing only those fitting labels moved the full-game searched score by {change(d)} points relative to the unpooled model. [Paired label ablation](../sketch5-mb-marginal-teacher/verified.json)"]
    if fallback.exists():
        s=read(fallback);d=s["comparisons"]["fallback_when_rerank_on"]
        text+=["","## Restrict the transformer to the decisions it trained on","",
               f"The training bank included only decisions with a usable search shortlist. The original deployment also used the learner when forecasting was unavailable. With the learned shortlist policy fixed, turning on its fallback moves changed the score by {change(d)} points. [Complete deployment ablation](../sketch5-mb-joint-fallback/verified.json)"]
    if offline.exists():
        r=read(offline); comp=r["iql_minus_clone"]; folder=offline.parent
        stats=[read(folder/f"data-{s}.json") for s in league.SEEDS]
        moves=sum(s["counts"]["fitting"]["actor_decisions"] for s in stats)
        td=sum(s["counts"]["fitting"]["td_decisions"] for s in stats)
        games=sum(s["summary"]["training_games"] for s in stats)
        text+=["","## Can offline RL identify better joint moves in logged full games?","",
              f"Both learners started with the same frozen transformer tokens and trained on {moves:,} logged search choices across {games:,} fitting games or partial games, partitioned by checkpoint seed. The critic used {td:,} observed transitions, terminal win/draw/loss and no intermediate reward. The imitation control gave all selected moves equal weight within opponent. IQL used a twin action critic, a 0.7-expectile state value and advantage-weighted imitation. Both changed only the choice among the searched proposals.",
              f"The IQL policy changed the full-game score by {change(comp)} percentage points relative to uniform imitation. The standalone actor and native preview remained Carol’s in both deployments.",
              "[Full-game checks and opponent breakdown](../sketch5-mb-joint-iql/verified.json) · [Offline training protocol](../sketch5-mb-joint-iql/protocol.md)"]
        if (folder/"branch-validation.json").exists():
            m=read(folder/"branch-validation.json")["searched"]
            q=m["summary"]["critic_greedy"]
            text+=[f"On 40 separate boards entered through search, the critic ranked {100*m['within_board_critic_pair_accuracy']:.1f}% of {m['within_board_strict_comparisons']} move pairs in the order of their measured terminal wins. Directly picking its highest value changed branch win score by {100*q['estimate']:+.2f} points ({100*q['paired_95'][0]:+.2f} to {100*q['paired_95'][1]:+.2f}) versus the original search. Each candidate had four terminal draws. [Measured alternatives](../sketch5-mb-joint-iql/branch-validation.json)"]
    if replies.exists():
        text+=["","## Learn the opposing move pair used by search","",
               "Both challengers keep the contextual actor and learn how opponents answer its joint orders. The second uses matched terminal continuations to choose which response forecast enters the fixed-budget search. Each scores the original 640 full games. [Prediction accuracy, win rates, and exact team matrix](../sketch5-mb-contextual-reply-learning/README.md)"]
    if joint_replies.exists():
        text+=["","The paired conditional-response test isolates the contribution of keeping the two simulated opposing moves statistically dependent. [Joint and marginal distributions on the same games](../sketch5-mb-joint-response/README.md)"]
    if transformer_replies.exists():
        text+=["","The contextual reply learner uses the existing transformer forward pass to score each opposing move and its response to the partner’s choice. [Additive and joint transformer heads](../sketch5-mb-transformer-reply/README.md)"]
    information=league.ROOT/"results/sketch5-mb-reply-information/verified.json"
    if information.exists():
        z=read(information)
        text+=["",f"On separate training-validation rosters, revealing the opponent’s already-committed joint order to six hypothetical worlds changed the full-game score by {100*z['delta']:+.2f} points. This advance-information diagnostic uses 128 full games per condition. [Protocol, exact teams and paired outcomes](../sketch5-mb-reply-information/README.md)"]
    if own_replies.exists():
        text+=["","We also trained our own allied joint policy directly on six matched terminal outcomes per command at real disagreements. [Counterfactual policy gradient and partner-interaction ablation](../sketch5-mb-own-joint-improvement/README.md)"]
    if decode.exists():
        text+=["","The response-selection study changes how the planner draws its six model-based replies. [Modal, stratified and ordinary samples from the same model](../sketch5-mb-reply-selection/README.md)"]
    if calibration.exists():
        text+=["","Episodic policy optimization tuned the strengths of the allied-command head and the opposing response model using full-game wins. [Four-way factorial on roster-disjoint matchups](../sketch5-mb-joint-policy-calibration/README.md)"]
    if teacher_study.exists():
        text+=["","We trained the public actor on every scored joint command from a training-only planner that could observe the opposing move. [Privileged teacher and public students](../sketch5-mb-privileged-joint-teacher/README.md)"]
    if later.exists():
        text+=["","A separate factorial compares learned and heuristic opposing moves in turns two and three of the simulated search. [Matched sampling and opponent-policy ablation](../sketch5-mb-joint-continuations/README.md)"]
    text+=["","## Connections to related RL experiments","",
           "Foerster and colleagues studied cooperative StarCraft control by varying one agent’s action while holding its partners’ actions fixed. Our two- and four-command designs use that credit-assignment idea with matched Pokémon simulator outcomes. In our setting a single actor observes both allied slots and can issue their joint order. [Counterfactual Multi-Agent Policy Gradients](https://arxiv.org/abs/1705.08926)",
           "VGC-Bench compared BC-initialized self-play, fictitious play and double oracle across team counts. Their generalization test favored training on more teams, while specialists were stronger on familiar matchups. Our expanded runs reserve complete tournament rosters and evaluate on reciprocal full games. [VGC-Bench experiments](https://github.com/cameronangliss/vgc-bench)"]
    text+=["","[Exact training and evaluation team matrix](team-matrices.json) · [Frozen league](../sketch5-mb-benchmark-league/README.md) · [Feedback protocol](../sketch5-mb-rectangle-ppo/protocol.md)"]
    if (OUT/"rollout-precision-and-beliefs.md").exists():
        text[2:2]=["[Joint training, rollout allocation and hidden-stat results](rollout-precision-and-beliefs.md)", ""]
    if (OUT/"staged-joint-training.md").exists():
        text[2:2]=["[Staged joint training and terminal move values](staged-joint-training.md)", ""]
    (OUT/"README.md").write_text("\n".join(text)+"\n")

if __name__=="__main__":
    main()

