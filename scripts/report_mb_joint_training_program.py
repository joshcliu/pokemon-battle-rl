"""Write a concise record of the linked joint-policy experiments from verified Sketch5 outputs."""
from pathlib import Path

import numpy as np

import eval_mb_contextual_replies as ev
import report_mb_contextual_replies as fmt

data=ev.data
league=ev.league
NAMES=("contextual-reply-learning","joint-response","own-joint-improvement","reply-information","reply-selection",
       "transformer-reply","joint-policy-calibration")


def directory(name):return data.ROOT/"results"/("sketch5-mb-"+name)


def read(study,file):return data.read(directory(study)/file)


def main():
    codes={}
    for study in NAMES:
        stage="diagnostic" if study=="reply-information" else "report"
        if study=="joint-policy-calibration" and (directory(study)/"training-recovery.json").exists():
            stage="report-recovered"
        code=int((data.ROOT/"runs"/("sketch5-mb-"+study)/(stage+".status")).read_text())
        assert code==0
        codes[study]={stage:code}
    reply=read(NAMES[0],"verified.json");joint=read(NAMES[1],"verified.json")
    own=read(NAMES[2],"validation.json");info=read(NAMES[3],"verified.json")
    decode=read(NAMES[4],"verified.json");tok=read(NAMES[5],"verified.json")
    cal=read(NAMES[6],"verified.json");factorial=read(NAMES[6],"factorial.json")
    scores={**reply["screen"],**{k:v["screen"] for k,v in joint["candidates"].items()},**tok["screen"]}
    for a,v in read(NAMES[2],"verified.json")["results"].items():scores[a]=v["screen"]
    if decode["selected"]:scores[decode["selected"]]=decode["screen"]
    if cal["screen"]:scores["jointcalibration"]=cal["screen"]
    continuations=None
    late_status=data.ROOT/"runs/sketch5-mb-joint-continuations/report.status"
    if late_status.exists() and int(late_status.read_text())==0:
        continuations=read("joint-continuations","selection.json")
        result=read("joint-continuations","verified.json")
        if result["selected"]:scores[result["selected"]]=result["screen"]
        codes["joint-continuations"]={"report":0}
    teacher=None
    teacher_status=data.ROOT/"runs/sketch5-mb-privileged-joint-teacher/report.status"
    if teacher_status.exists() and int(teacher_status.read_text())==0:
        teacher=read("privileged-joint-teacher","selection.json")
        for a,item in read("privileged-joint-teacher","verified.json")["results"].items():scores[a]=item["screen"]
        codes["privileged-joint-teacher"]={"report":0}
    crossed=None
    for name,stage in (("crossed-allies","report"),("partner-proposals","report"),("crossed-policy-iteration","screen"),("two-reply-planning","screen")):
        status=data.ROOT/"runs"/("sketch5-mb-"+name)/(stage+".status")
        if not status.exists() or int(status.read_text())!=0:continue
        verified=read(name,"verified.json")
        codes[name]={stage:0}
        if name=="crossed-allies":
            crossed=verified
            scores.update({a:v["screen"] for a,v in verified["results"].items()})
        elif verified["screen"]:
            arm={"partner-proposals":"partnerproposals","crossed-policy-iteration":"crossedreturnactor",
                 "two-reply-planning":"tworeplyplan"}[name]
            scores[arm]=verified["screen"]
    mixed=None
    prior=None
    distilled=None
    for name in ("mixed-rollin","ppo-reply-prior","reply-search-distillation"):
        status=data.ROOT/"runs"/("sketch5-mb-"+name)/"report.status"
        if not status.exists() or int(status.read_text())!=0:continue
        value=read(name,"verified.json");codes[name]={"report":0}
        if name=="mixed-rollin":
            mixed=value
            scores.update({a:r["screen"] for a,r in mixed["results"].items()})
        elif name=="ppo-reply-prior":
            prior=read(name,"selection.json")
            if value["screen"]:scores["pporeplyprior"]=value["screen"]
        else:
            distilled=read(name,"selection.json")
            if value["screen"]:scores[distilled["selected"]]=value["screen"]
    new_studies={}
    for name in ("joint-payoff","replacement-policy","payoff-and-replacement","natural-payoffs","joint-return-gradient","natural-breadth","natural-actor-ppo","learned-horizon","ppo-shortlist","joint-forecast-state","ppo-step-size","confident-joint-correction","belief-action-ppo","residual-reply-ppo","forecast-joint-credit","belief-training-factorial","wide-partner-credit","roster-order-forecast","roster-reply-training","aligned-partner-training","decision-weighted-replies","reply-conditioned-returns","public-proposal-returns","ppo-alternative-moves","terminal-leaf-values","world-risk-ppo","search-aware-proposals","competitive-final-ppo","slot-symmetric-ppo","hidden-reserve-belief","matchup-ppo-router","onpolicy-final-critic","two-sided-slot-symmetry","actor-first-joint-ppo","final-actor-components","joint-actor-replication","action-value-credit","terminal-override","final-order-symmetry","augmented-joint-actor","champion-proposal-coverage","pessimistic-proposals","fallen-allies","fallen-ppo-proposals","coupled-shortlist-choice","joint-proposal-width","search-guided-heads","onpolicy-search-credit","public-move-locks","executed-offer-distillation","coupled-executed-moves","interaction-prioritized-heads","rollout-precision","tournament-spread-belief","spread-factorial","shared-rollout-credit","expanded-joint-selector","expanded-proposer-replication","contextual-move-critic","staged-joint-credit","physical-joint-ppo","late-joint-ppo","first-disagreement","first-joint-credit","full-menu-credit"):
        status=data.ROOT/"runs"/("sketch5-mb-"+name)/"report.status"
        if not status.exists() or int(status.read_text())!=0:continue
        checked=read(name,"verified.json")
        selection=read(name,"selection.json")
        new_studies[name]=selection
        codes[name]={"report":0}
        if checked["screen"]:
            arm="payoffandreserve" if name=="payoff-and-replacement" else selection["selected"]
            if name=="joint-forecast-state":
                from eval_mb_joint_forecast_state import LABEL
                arm=LABEL[arm]
            if name=="ppo-step-size":arm="scaledpairedppo"
            scores[arm]=checked["screen"]
    baseline=reply["baseline"];best=max(scores,key=lambda a:scores[a]["weighted_score"])
    if baseline["weighted_score"]>=scores[best]["weighted_score"]:best="context"
    scores={"context":baseline,**scores}
    paired={};confirmed={}
    for arm,s in scores.items():
        assert s["games"]==640
        if arm!="context":paired[arm]=ev.evaluation.compare(ev.CONTEXT,ev.evaluation.label(arm),"screen",list(data.SEEDS))
        if s["weighted_score"]>=.7:
            from unittest.mock import patch
            with patch.dict(league.PANELS,{"confirmation":(5,9)}):
                confirmed[arm]=ev.evaluation.verify(arm,"confirmation",1280)
    dest=directory("seventy")
    titles={"context":"Contextual actor with original BC replies","learnedreply":"Learned opposing replies",
        "returngatedreply":"Terminal-return gate for switching reply models","jointconditional":"Condition the second opposing move on the first",
        "jointmarginal":"Average over the first opposing move","tokenunary":"Transformer reply head, per-ally scores",
        "tokenjoint":"Transformer reply head, paired scores","modalreply":"Most probable joint opponent reply",
        "stratifiedreply":"Stratified opposing-reply draws","jointcalibration":"Jointly calibrated allied and opposing strengths",
        "owndirectadd":"Counterfactual gradient for allied moves","owndirectjoint":"Counterfactual gradient with allied interaction",
        "teacherally":"Public student of the informed planner","teacherpair":"Informed planner student with a learned partner interaction",
        "heuristicmodal":"Modal heuristic in later simulated turns","learnedlatersample":"Learned sampled replies in later simulated turns",
        "learnedlatermodal":"Learned modal replies in later simulated turns",
        "crossedally":"Counterfactual returns for each allied command",
        "crossedpair":"Counterfactual returns with a partner interaction",
        "partnerproposals":"Partner-completed eight-move shortlist",
        "crossedreturnactor":"Joint actor trained to maximize counterfactual returns",
        "tworeplyplan":"Plan the allied pair against the top two opposing replies",
        "incumbentrollin":"Allied critic trained on incumbent positions",
        "mixedrollin":"Allied critic trained on incumbent and challenger positions",
        "pporeplyprior":"Public opponent forecast using the PPO battle prior",
        "replychoiceonly":"Opponent model fitted to observed joint choices",
        "replysearchteacher":"Opponent model fitted to observed choices and champion search rankings",
        "payoffaverage":"Allied payoff averaged over opposing orders","payoffconditional":"Reply-conditioned allied payoff",
        "reserveleaf":"Frozen value for mandatory replacements","reservereturn":"Learned terminal return for mandatory replacements",
        "payoffandreserve":"Reply-conditioned moves plus learned mandatory replacements",
        "payoffnatural":"Natural-reply terminal credit for allied moves",
        "payoffaugmented":"Natural terminal credit augmented with forced replies",
        "detachedbelief":"Opponent forecast with detached terminal gradient",
        "jointreturnbelief":"Joint terminal gradient for the forecast and paired command value",
        "naturalwide":"Natural returns on more distinct boards","naturaldeep":"More natural return draws on each board",
        "terminalbudgetppo":"Equal-outcome-budget terminal PPO","pairedreturnppo":"Proposal PPO with matched joint-command advantages",
        "terminalshortppo":"Short terminal PPO","globalhorizon":"Learned constant search horizon weights",
        "actionhorizon":"Learned action-dependent search horizons","lasthorizon":"Third simulated turn only",
        "proposalshortlist":"PPO proposals with the incumbent final prior","proposalprior":"Incumbent proposals with the PPO final prior",
        "publicprotectstreak":"Correct public Protect streaks","publicswitchhazards":"Restore public switch hazards",
        "publicstreakandhazards":"Correct Protect streaks and public switch hazards","scaledpairedppo":"Joint PPO update calibrated on unused terminal draws",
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
        "widealignedjoint":"Partner-dependent action values trained with the deployed forecast"}
    target=bool(any(v["weighted_score"]>=.70 for v in confirmed.values()))
    md=["# What joint training changed","",f"The highest weighted development score in this series was **{fmt.percent(scores[best]['weighted_score'])}** for {titles[best]}. Each score uses 640 complete games from native team preview, including both seats, four checkpoint seeds, 16 roster pairings, and five opponents. The screen has been reused across experiments.",
        "",f"The target requires 70% on the screen and on a separate 1,280-game confirmation. {('At least one candidate passed both.' if target else 'No candidate in this series has cleared both thresholds.')}",
        "","| Policy | League score | Change from original contextual actor, points [paired 95%] |","|---|---:|---:|"]
    for a,s in scores.items():
        md.append(f"| {titles[a]} | {fmt.percent(s['weighted_score'])} | {fmt.difference(paired[a]) if a in paired else 'Reference'} |")
    predicted=[read(NAMES[0],f"prediction-{s}.json")["comparison"] for s in data.SEEDS]
    acc=lambda key:np.mean([r[key]["weighted_top1"] for r in predicted])
    j=joint["conditional_minus_marginal"];tc=tok["joint_minus_additive"];fc=factorial["contrasts"]["both"]
    own_pair=own["metrics"]["interaction_minus_additive"];lo,hi=info["paired_95"]
    md+=["","## What to train","",
        f"**Predict the opposing pair from the board.** Held-out exact-pair accuracy improved from {fmt.percent(acc('original'))} to {fmt.percent(acc('learned'))} across {predicted[0]['original']['n']} decisions. On 128 other full-game trajectories using the prediction-validation rosters, letting the planner see the actual committed opposing command changed its weighted score from {fmt.percent(info['weighted'][0])} to {fmt.percent(info['weighted'][1])}, a gain of {fmt.points(info['delta'])} points [{fmt.points(lo)}, {fmt.points(hi)}]. The advance-information experiment is outside the league and cannot be used during play. [Opponent-model results](../sketch5-mb-contextual-reply-learning/README.md) · [Information diagnostic](../sketch5-mb-reply-information/README.md)",
        "",f"**Measure whether explicit move coupling adds anything.** For the small reply model, retaining partner dependence changed full-game score by {fmt.difference(j)} points relative to the marginal control with the same coefficients. In the transformer comparison the paired head changed score by {fmt.difference(tc)} points relative to the per-ally head. [Paired sampling control](../sketch5-mb-joint-response/README.md) · [Transformer ablation](../sketch5-mb-transformer-reply/README.md)",
        "",f"**Train our allies on identifiable counterfactuals.** The direct policy-gradient learners reused {own['unique_fit_boards']} distinct fitting boards and {own['unique_validation_boards']} validation boards at real disagreements. Only {own['complete_fit']} fitting and {own['complete_validation']} validation boards contained all four measured crossed orders in the deployed shortlist. On validation, the interaction changed branch score by {fmt.points(own_pair['delta'])} points relative to the additive model. [Allied actor experiment](../sketch5-mb-own-joint-improvement/README.md)",
        "",f"**Test coordination using full-game rewards.** Three generations of episodic policy search adjusted the strength of the allied joint-command prior and the learned opposing reply model together. The independent fitting-roster factorial measured a combined change of {fmt.points(fc['delta'])} points [{fmt.points(fc['paired_95'][0])}, {fmt.points(fc['paired_95'][1])}]. [Full factorial](../sketch5-mb-joint-policy-calibration/README.md) · [Sampling alternatives](../sketch5-mb-reply-selection/README.md)"]
    examples=[r for r in info["fixtures"] if Path(r["own"]).stem=="MB27" and Path(r["foe"]).stem=="MB393" and r["sim"]==1855100920]
    if teacher:
        m=read("privileged-joint-teacher","fit-2.json")
        md+=["",f"**Distill the informed planner into a public actor.** This experiment labeled every shortlisted move across {m['fitting_rows']:,} distinct fitting turns, including {m['fitting_cycle_rows']:,} where the extra partner interaction could be estimated. Selection used public-play decisions on separate rosters. [Teacher, students and full-game outcomes](../sketch5-mb-privileged-joint-teacher/README.md)"]
    diagnostic_file=data.ROOT/"runs/sketch5-mb-opponent-style/diagnostic.status"
    if diagnostic_file.exists() and int(diagnostic_file.read_text())==0:
        style=read("opponent-style","decision.json")
        codes["opponent-style"]={"diagnostic":0}
        md+=["",f"Supplying the true opponent identity to five separate move calibrations changed held-out exact-pair accuracy by {fmt.points(style['specialist_gain'])} points. [Opponent-style diagnostic](../sketch5-mb-opponent-style/README.md)"]
    if continuations:
        md+=["","The later-turn experiment trained the opponent policy used after the first simulated move. Its four-way ablation varied learned versus heuristic play and modal versus sampled replies on matched full games. [Later opposing turns and selection results](../sketch5-mb-joint-continuations/README.md)"]
    if examples:
        r=examples[0];j=r["first_changed_request"];a,b=[p["actions"][j] for p in r["trials"]]
        assert a["opposing_order"]==b["opposing_order"] and r["trials"][0]["reward"]==-1 and r["trials"][1]["reward"]==1
        md+=["","## A replay where the opposing pair mattered","",
            f"MB27 faced MB393 against the frozen heuristic-search champion, checkpoint seed {r['seed']}, simulator seed {r['sim']}. On turn {a['turn']}, both opposing Pokémon targeted slot 1 with Dragon Claw and Sucker Punch. The ordinary planner chose Muddy Water plus Dragon Pulse. With advance knowledge it used Protect in slot 1 and kept Dragon Pulse against the same target. The ordinary full-game trajectory lost and the informed one won. Later actions could also change. [Paired move logs](../sketch5-mb-reply-information/verified.json)"]
    if crossed:
        count=read("crossed-allies","fit.json")
        comp=crossed["interaction_vs_additive"]
        md+=["","## Learning both allied moves from complete counterfactuals","",
            f"The modal-reply planner supplied {count['fit']} fitting positions and {count['held']} roster-disjoint validation positions. Each had two legal commands per ally, all four combinations in the incumbent shortlist, and eight matched terminal draws per combination. Across {count['terminal']:,} finished battles, both learning methods used the same outcomes. On the 640-game league, adding a learned partner interaction changed full-game win rate by {fmt.difference(comp)} points relative to the shared per-Pokémon correction. [Counterfactual training and league results](../sketch5-mb-crossed-allies/README.md)"]
        if "partner-proposals" in codes:
            md+=["","A companion pilot changed the last two of the eight proposals to include more complete partner combinations. [Proposals, usage and full-game outcomes](../sketch5-mb-partner-proposals/README.md)"]
        if "crossed-policy-iteration" in codes:
            md+=["","A direct policy-improvement step optimized expected terminal wins over the same four commands with a penalty for departing from the incumbent. [Joint actor and validation outcomes](../sketch5-mb-crossed-policy-iteration/README.md)"]
        if "two-reply-planning" in codes:
            md+=["","We also tested the allied planner against its two most probable opposing move pairs on fresh training-roster games. [Two-reply validation and league decision](../sketch5-mb-two-reply-planning/README.md)"]
        info_status=data.ROOT/"runs/sketch5-mb-crossed-reply-information/diagnostic.status"
        if info_status.exists() and int(info_status.read_text())==0:
            x=read("crossed-reply-information","verified.json")["validation"][-1]
            codes["crossed-reply-information"]={"diagnostic":0}
            md+=["",f"On the 70 held-out crossed positions, telling the existing planner the opposing order in advance changed its selected move on {x['changed']} positions. Its measured branch-win change was {fmt.points(x['delta'])} points [{fmt.points(x['interval'][0])}, {fmt.points(x['interval'][1])}]. [Paired informed-search diagnostic](../sketch5-mb-crossed-reply-information/README.md)"]
        if mixed:
            d=mixed["mixed_vs_incumbent_only"]
            md+=["",f"Training the same allied critic with half its positions supplied by a frozen challenger changed the 640-game score by {fmt.difference(d)} points relative to all-incumbent collection. Both arms used equal terminal-game budgets. [Full-game scores and exact fixtures](../sketch5-mb-mixed-rollin/README.md) · [Same-board and cross-matchup transfer](../sketch5-mb-mixed-rollin/transfer.md)"]
            status=data.ROOT/"runs/sketch5-mb-followup-policy/report.status"
            if status.exists() and int(status.read_text())==0:
                follow=read("followup-policy","verified.json")
                d=follow["metrics"]["own_minus_original"]
                codes["followup-policy"]={"report":0}
                md+=["",f"On {len(follow['boards'])} positions reached after a challenger deviation, using the challenger for the later turns of training continuations changed fresh-draw win score by {100*d['mean']:+.2f} points [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}]. [Continuation-policy comparison](../sketch5-mb-followup-policy/README.md)"]
        if prior:
            md+=["",f"Calibrating a frozen PPO transformer to predict opposing orders changed the planner’s score by {100*prior['delta']:+.2f} points on 128 paired validation games. [Forecast accuracy and validation games](../sketch5-mb-ppo-reply-prior/README.md)"]
        if distilled:
            d=distilled["paired"]["teacher_vs_hard"]
            md+=["",f"Adding the opposing champions’ rankings of alternative joint commands to their executed commands changed full-game validation by {100*d['delta']:+.2f} points relative to fitting executed commands alone. [Teacher supervision and exact game matrix](../sketch5-mb-reply-search-distillation/README.md)"]
    else:
        md+=["","## Recommended next joint-policy test","",
        "Keep one actor in charge of both allied Pokémon. Use the best public reply model from the league table as the starting planner. On training-roster games against both archived champions, deliberately collect decisions admitting two plausible commands per ally and all four legal combinations. Include offensive and defensive combinations, along with a randomly sampled comparison group. Finish each branch under matched simulator draws. Reserve separate draws to check whether changing one ally’s move changes which partner move wins. Record the frequency of such decisions in ordinary play.",
        "Train two heads from the same actor on the same branches, one with shared per-ally values and one with an additional partner interaction. Compare terminal wins from full native preview on matched rosters. This asks whether actual battle outcomes contain a transferable coordination signal after the first opposing reply is modeled well."]
    if "joint-payoff" in new_studies:
        d=new_studies["joint-payoff"]["paired"]["conditional_minus_average"]
        md+=["",f"Training on all eight combinations of four allied moves and two opposing replies changed full-game validation by {100*d['delta']:+.2f} points when the critic could distinguish the replies. [Crossed payoff experiment and fixtures](../sketch5-mb-joint-payoff/README.md)"]
    if "replacement-policy" in new_studies:
        r=new_studies["replacement-policy"]
        md+=["",f"A critic specialized to mandatory replacements scored {r['scores']['reservereturn']:.2%} on the matched 128-game validation panel, versus {r['scores']['incumbent']:.2%} for the incumbent. [Learned reserve decisions](../sketch5-mb-replacement-policy/README.md)"]
    if "payoff-and-replacement" in new_studies:
        r=new_studies["payoff-and-replacement"]
        md+=["",f"On 256 new reciprocal full games the combined critics scored {r['scores']['both']:.2%} and their incumbent scored {r['scores']['incumbent']:.2%}. [Matched factorial, roster pairs and lineups](../sketch5-mb-payoff-and-replacement/README.md)"]
    if "natural-payoffs" in new_studies:
        d=new_studies["natural-payoffs"]["paired"]["conditional_minus_average"]
        md+=["",f"With eight natural terminal draws per action available, adding forced-reply labels changed the full-game validation score by {100*d['delta']:+.2f} points [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}]. [Natural terminal credit and fresh-draw comparisons](../sketch5-mb-natural-payoffs/README.md)"]
    if "joint-return-gradient" in new_studies:
        d=new_studies["joint-return-gradient"]["paired"]["conditional_minus_average"]
        md+=["",f"Allowing terminal wins to train the opponent forecast through the allied command value changed score by {100*d['delta']:+.2f} points [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}] against the detached-gradient control on 128 full games. [Game-return gradient experiment](../sketch5-mb-joint-return-gradient/README.md) · [Transfer from forced to natural replies](../sketch5-mb-natural-payoffs/transfer.md)"]
    if "natural-breadth" in new_studies:
        d=new_studies["natural-breadth"]["paired"]["conditional_minus_average"]
        md+=["",f"At equal terminal-outcome budgets, training on four times as many distinct positions changed full-game score by {-100*d['delta']:+.2f} points [{-100*d['interval'][1]:+.2f}, {-100*d['interval'][0]:+.2f}] relative to using four times as many draws on each position. [Training breadth experiment](../sketch5-mb-natural-breadth/README.md) · [Fresh-draw label quality](../sketch5-mb-natural-payoffs/draw-budget.md)"]
    if "natural-actor-ppo" in new_studies:
        d=new_studies["natural-actor-ppo"]["results"]["searched"]["paired"]["pairedreturnppo_minus_terminalbudgetppo"]
        md+=["",f"Training the proposal transformer's final block and joint-command head using PPO with matched natural continuations changed full-game validation by {100*d['delta']:+.2f} points [{100*d['interval'][0]:+.2f}, {100*d['interval'][1]:+.2f}] compared with terminal PPO at an equal outcome budget. [Actor checkpoints, team matrix and validation results](../sketch5-mb-natural-actor-ppo/README.md)"]
    if "learned-horizon" in new_studies:
        d=new_studies["learned-horizon"]["scores"]
        md+=["",f"Learning action-dependent contributions for the three simulated turns scored {d['actionhorizon']:.2%} on 128 matched validation games, versus {d['incumbent']:.2%} for the incumbent's weights. [Horizon ablation and exact fixtures](../sketch5-mb-learned-horizon/README.md)"]
    if "joint-forecast-state" in new_studies:
        d=new_studies["joint-forecast-state"]["scores"]
        md+=["",f"Correcting public Protect streaks and entry hazards in search scored {d['both']:.2%} on 128 paired full games, versus {d['original']:.2%} with the archived board reconstruction. [Native simulator checks and frozen-policy comparison](../sketch5-mb-joint-forecast-state/README.md)"]
    if (directory("natural-actor-ppo")/"learning.md").exists():
        md+=["","[PPO learning curves on held-out joint commands](../sketch5-mb-natural-actor-ppo/learning.md) · [Individual move and partner credit](../sketch5-mb-natural-actor-ppo/partner-credit.md)"]
    if "ppo-step-size" in new_studies:
        d=read("ppo-step-size","fit.json")
        md+=["",f"Calibrating the PPO logit update selected a multiplier of {d['scale']} and changed expected branch win score by {100*d['gain']:+.2f} points on separate fitting fixtures. [Update-size experiment and full-game gate](../sketch5-mb-ppo-step-size/README.md)"]
    if "ppo-shortlist" in new_studies:
        d=new_studies["ppo-shortlist"]["scores"]
        md+=["",f"On 256 reciprocal games, changing only the shortlist to PPO scored {d['proposalshortlist']:.2%}, changing only the final action prior scored {d['proposalprior']:.2%}, and changing both scored {d['pairedreturnppo']:.2%}. Their matched incumbent scored {d['incumbent']:.2%}. [Proposal and final decision experiment](../sketch5-mb-ppo-shortlist/README.md)"]
    if (directory("ppo-shortlist")/"changed-games.md").exists() and (directory("natural-actor-ppo")/"search-traces.md").exists():
        md+=["","[First differing commands in the two wins](../sketch5-mb-ppo-shortlist/changed-games.md) · [Action changes on the 128-game panel](../sketch5-mb-natural-actor-ppo/search-traces.md) · [Where trial returns identify better joint moves](../sketch5-mb-natural-actor-ppo/margin-credit.md)"]
    if "belief-action-ppo" in new_studies:
        s=new_studies["belief-action-ppo"]["scores"]
        md+=["",f"Training the final choice among the eight searched commands scored {s['searchterminalppo']:.2%} with terminal PPO, {s['beliefactionppo']:.2%} with a public opponent forecast, and {s['pairedbeliefactionppo']:.2%} with the forecast plus paired terminal returns. The matched incumbent scored {s['incumbent']:.2%}. [Full-game results, search variants and team assignments](../sketch5-mb-belief-action-ppo/README.md)"]
        if (directory("belief-action-ppo")/"branch-learning.md").exists():
            md+=["","[Checkpoint-by-checkpoint changes in joint moves and branch returns](../sketch5-mb-belief-action-ppo/branch-learning.md)"]
    if "ppo-alternative-moves" in new_studies:
        study = new_studies["ppo-alternative-moves"]
        updated = study["paired"]["returntrainedalternateppo/alternateppo"]
        lo, hi = updated["interval"]
        md += ["", f"Updating PPO on terminal returns for four legal alternatives outside the incumbent shortlist changed full-game score by {100*updated['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}] relative to the original PPO ordering, with the original final policy prior. [Fresh full games, independent-draw comparisons and exact teams](../sketch5-mb-ppo-alternative-moves/README.md)"]
    if "fallen-allies" in new_studies:
        r=new_studies["fallen-allies"]["scores"]
        md+=["",f"Restoring earlier knockouts inside search scored {r['nativefallencounter']:.2%}, correcting Last Respects in move ranking scored {r['rankfallenpower']:.2%}, and combining them scored {r['nativeandrankfallen']:.2%}. The frozen selector scored {r['jointterminaloverride']:.2%} on those fixtures. [Native mechanics check and matched full games](../sketch5-mb-fallen-allies/README.md)"]
    if "pessimistic-proposals" in new_studies:
        r=new_studies["pessimistic-proposals"]
        d=r["paired"]["pessimisticpairvalue/bootstrappedpairmean"]
        lo,hi=d["interval"]
        md+=["",f"Using the lower tenth percentile of fitted action values changed full-game score by {100*d['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}] versus selecting by their mean. [Independent matched teams and conservative RL comparison](../sketch5-mb-pessimistic-proposals/README.md)"]
    if "champion-proposal-coverage" in new_studies:
        r=new_studies["champion-proposal-coverage"]
        rates=r["scores"]
        md+=["",f"Training the two outside PPO proposals on independently scored coverage reached {rates['coveredpairproposal']:.2%} on 128 new full games. Their mean-return control scored {rates['meanpairproposal']:.2%} and the 67.92% incumbent scored {rates['jointterminaloverride']:.2%} on those fixtures. [Native counterfactuals, move-pool diagnostics and exact matchups](../sketch5-mb-champion-proposal-coverage/README.md)"]
    if "augmented-joint-actor" in new_studies:
        r = new_studies["augmented-joint-actor"]
        delta = r["interaction"]
        lo, hi = delta["interval"]
        md += ["", f"Changing the physical slot labels while training the override actor and averaging those labels during play produced an interaction of {100*delta['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}] on a separate 128-game panel. [Training and scoring factorial with exact matchups](../sketch5-mb-augmented-joint-actor/README.md)"]
    if "final-order-symmetry" in new_studies:
        rates = new_studies["final-order-symmetry"]["scores"]
        md += ["", f"Averaging the final trained PPO actor over allied slots scored {rates['alliedfinalorderppo']:.2%}, and averaging both sides scored {rates['symmetricfinalorderppo']:.2%}. Native PPO scored {rates['sharedfinalcritic']:.2%} on the same 128 fixtures. [Coordinate disagreements, final commands and matched games](../sketch5-mb-final-order-symmetry/README.md)"]
    if "terminal-override" in new_studies:
        result = new_studies["terminal-override"]
        rates = result["scores"]
        md += ["", f"Learning when to execute the shared PPO actor's joint order on real search disagreements scored {rates['publicterminaloverride']:.2%} with public search features and {rates['jointterminaloverride']:.2%} with the transformer. Fixed search scored {rates['symmetricbattleppo']:.2%} and always executing PPO scored {rates['sharedfinalcritic']:.2%} on the same 128 games. [Matched terminal outcomes, paired intervals and exact teams](../sketch5-mb-terminal-override/README.md)"]
    if "competitive-final-ppo" in new_studies:
        result = new_studies["competitive-final-ppo"]
        diff = result["paired"]["targetedfinalppo/uniformfinalppo"]
        lo, hi = diff["interval"]
        md += ["", f"Training PPO on partner-sensitive turns changed full-game score by {100*diff['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}] compared with uniformly sampled turns from the same champion games. [Equal-budget final-action PPO and all teams](../sketch5-mb-competitive-final-ppo/README.md)"]
    if "action-value-credit" in new_studies:
        result = new_studies["action-value-credit"]
        diff = result["paired"]["actioncreditfinalppo/statecreditfinalppo"]
        lo, hi = diff["interval"]
        md += ["", f"With returns from all four checkpoint seeds pooled, action-conditioned credit changed full-game PPO score by {100*diff['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}] relative to cross-fitted state-value credit. [Terminal predictors, actor fits and exact matchups](../sketch5-mb-action-value-credit/README.md)"]
    if "joint-actor-replication" in new_studies:
        rep = new_studies["joint-actor-replication"]["panels"]["replication"]
        lo, hi = rep["interval"]
        md += ["", f"On a third independent selection panel of 256 games per policy, the frozen shared PPO player changed score by {100*rep['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]. [All three panels, exact matchups and league decision](../sketch5-mb-joint-actor-replication/README.md)"]
    if "final-actor-components" in new_studies:
        rates = new_studies["final-actor-components"]["scores"]
        md += ["", f"Isolating the public correction of the joint PPO scorer yielded {rates['onlypublicfinalppo']:.2%} on full games. The transformer correction alone scored {rates['onlytransformerfinalppo']:.2%}. [Matched actor ablation and league results](../sketch5-mb-final-actor-components/README.md)"]
    if "actor-first-joint-ppo" in new_studies:
        delta = new_studies["actor-first-joint-ppo"]["paired"]["projectedjointppo/cappedjointppo"]
        lo, hi = delta["interval"]
        md += ["", f"After limiting critic gradient magnitude, removing the part opposing the policy gradient changed full-game score by {100*delta['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]. [Exact third-update replay, all teams and win rates](../sketch5-mb-actor-first-joint-ppo/README.md)"]
    if "two-sided-slot-symmetry" in new_studies:
        forecast = read("two-sided-slot-symmetry","forecast.json")
        if forecast["selected"]:
            delta = new_studies["two-sided-slot-symmetry"]["paired"]["interaction"]
            lo, hi = delta["interval"]
            md += ["", f"The interaction between averaging allied PPO and opposing-reply coordinates was {100*delta['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]. [Two-sided factorial and exact teams](../sketch5-mb-two-sided-slot-symmetry/README.md)"]
        else:
            md += ["", "Neither active-slot averaging scheme improved the opponent forecast enough for the full-game factorial. [Paired forecast validation](../sketch5-mb-two-sided-slot-symmetry/forecast.md)"]
    if (directory("competitive-final-ppo")/"terminal-credit.md").exists():
        md += ["", "[How often the three joint commands produce different terminal outcomes under the same randomness](../sketch5-mb-competitive-final-ppo/terminal-credit.md) · [Causal single-turn replay interventions](../sketch5-mb-competitive-final-ppo/matched-replays.md)"]
    if (directory("onpolicy-final-critic")/"critic-calibration.md").exists():
        md += ["", "[Held-out win-probability calibration on exactly the same boards](../sketch5-mb-onpolicy-final-critic/critic-calibration.md)"]
    if "onpolicy-final-critic" in new_studies:
        result = new_studies["onpolicy-final-critic"]
        diff = result["paired"]["sharedfinalcritic/detachedfinalcritic"]
        lo, hi = diff["interval"]
        md += ["", f"With PPO collecting complete games under the deployed search policy, sharing the value gradient with the actor changed score by {100*diff['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}] versus the matched detached-critic learner. [On-policy training curves, games and team matrix](../sketch5-mb-onpolicy-final-critic/README.md)"]
    if "matchup-ppo-router" in new_studies:
        rates = new_studies["matchup-ppo-router"]["scores"]
        md += ["", f"Choosing the planner once at the opening scored {rates['matchupbanditppo']:.2%} for clipped PPO and {rates['matchupadvantageridge']:.2%} for ridge regression across 128 selection games. The fixed incumbent scored {rates['alternatepponoprior']:.2%}. [Opening choices, exact teams and matched full-game outcomes](../sketch5-mb-matchup-ppo-router/README.md)"]
    if "slot-symmetric-ppo" in new_studies:
        scores_by_arm = new_studies["slot-symmetric-ppo"]["scores"]
        md += ["", f"Averaging PPO across active-slot labels scored {scores_by_arm['symmetricoutsideppo']:.2%} when applied to the two additional proposals and {scores_by_arm['symmetricbattleppo']:.2%} when applied to all eight. The matched baseline scored {scores_by_arm['alternatepponoprior']:.2%}. [Legal action checks and full games](../sketch5-mb-slot-symmetric-ppo/README.md)"]
    if (directory("hidden-reserve-belief")/"public-results.md").exists():
        md += ["", "[Opponent reserve probabilities on sheets with publicly identifiable leads](../sketch5-mb-hidden-reserve-belief/public-results.md)"]
    if (directory("verified-partner-reversals")/"terminal.json").exists():
        held = read("verified-partner-reversals","terminal.json")["stats"]["held"]
        md += ["", f"Both predicted signs of a partner-dependent preference appeared in actual terminal outcomes on {held['both']} of {held['boards']} held-out boards. [Four-command terminal audit](../sketch5-mb-verified-partner-reversals/README.md)"]
    if "search-aware-proposals" in new_studies:
        result = read("search-aware-proposals","branches.json")["stats"]["held"]
        gain = result["metrics"]["executed_vs_mean"]
        lo, hi = gain["interval"]
        md += ["", f"Across the six ways to offer two outside moves, search could execute different moves on {result['variable']} of {result['boards']} held-out boards. Giving PPO the executed move’s terminal return changed branch score by {100*gain['mean']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}] relative to training on the two proposals’ average return. [Search-aware PPO and matched controls](../sketch5-mb-search-aware-proposals/README.md) · [Terminal credit by opponent](../sketch5-mb-search-aware-proposals/credit.md)"]
    if "world-risk-ppo" in new_studies:
        check = read("world-risk-ppo","branches.json")["held"]
        lo, hi = check["interval"]
        md += ["", f"Allowing an ahead or behind player to put different weights on unfavorable and favorable simulated worlds changed paired terminal score by {100*check['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}] on separate boards. [Fitted risk rule and full-game gate](../sketch5-mb-world-risk-ppo/README.md)"]
    if "terminal-leaf-values" in new_studies:
        d = new_studies["terminal-leaf-values"]["paired"]["bench"]
        lo, hi = d["interval"]
        md += ["", f"Learning the value of projected positions from actual terminal outcomes, including reserve matchups, changed full-game score by {100*d['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}] against the frozen leaf evaluator. [Identical proposals and simulated worlds](../sketch5-mb-terminal-leaf-values/README.md)"]
    if "public-proposal-returns" in new_studies:
        trial = new_studies["public-proposal-returns"]
        gate = trial["paired"]["publicpairandforecast/decisionweightedreply"]
        lo, hi = gate["interval"]
        md += ["", f"Limiting the trained chooser to the public candidate pair on which it received terminal feedback changed full-game score by {100*gate['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}] against the updated forecast alone. [On-policy collection, six-arm comparison and fresh team matrix](../sketch5-mb-public-proposal-returns/README.md)"]
    if "decision-weighted-replies" in new_studies:
        d = new_studies["decision-weighted-replies"]["paired"]["vs_uniform"]
        lo, hi = d["interval"]
        md += ["", f"Giving fourfold weight to opposing moves that changed the informed allied response changed full-game score by {100*d['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}] against uniform training on 256 matched games. [Four forecasters and exact team matrix](../sketch5-mb-decision-weighted-replies/README.md)"]
        extra = directory("decision-weighted-replies")
        if (extra / "reply-shortlist.md").exists() and (extra / "error-analysis.md").exists():
            md += ["", "[Opposing move and target errors on influential turns](../sketch5-mb-decision-weighted-replies/error-analysis.md) · [Choosing three replies by estimated cost](../sketch5-mb-decision-weighted-replies/reply-shortlist.md)"]
    if "reply-conditioned-returns" in new_studies:
        d = new_studies["reply-conditioned-returns"]["paired"]["both_vs_frozen"]
        lo, hi = d["interval"]
        md += ["", f"Training the opponent forecast and adding a terminal-trained allied chooser changed full-game score by {100*d['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}] versus freezing both. [Four-way gameplay comparison and counterfactual terminal wins](../sketch5-mb-reply-conditioned-returns/README.md)"]
        coverage_file = directory("reply-conditioned-returns") / "action-coverage.json"
        if coverage_file.exists():
            actions = data.read(coverage_file)["rows"]
            changed = [r for r in actions if r["changed"]]
            outside = sum(r["third"] for r in changed)
            md += ["", f"On {len(actions)} held-out replay decisions, the allied chooser changed {len(changed)} moves. Of those, {outside} were outside the original and informed choices used to design the paired training comparisons. [Action coverage](../sketch5-mb-reply-conditioned-returns/action-coverage.md) · [Independent terminal draws](../sketch5-mb-reply-conditioned-returns/return-reliability.md)"]
    if "aligned-partner-training" in new_studies:
        alignment = new_studies["aligned-partner-training"]["paired"]["alignment"]
        lo, hi = alignment["interval"]
        md += ["", f"Training the partner head with the same opponent forecasts used in deployment changed full-game score by {100*alignment['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}] relative to using its original training forecasts. Both models used the same terminal outcomes. [Joint actor and forecaster comparison](../sketch5-mb-aligned-partner-training/README.md)"]
    if "roster-reply-training" in new_studies:
        r = new_studies["roster-reply-training"]["scores"]
        md += ["", f"Retraining the learned opponent adjustment on six public roster encodings scored {r['trainedrosterreplies']:.2%} on the same 128 games, versus {r['publicrosterensemble']:.2%} with the previous learned weights. [Joint reply training, control and full-game scores](../sketch5-mb-roster-reply-training/README.md)"]
    if "roster-order-forecast" in new_studies:
        r = new_studies["roster-order-forecast"]["scores"]
        md += ["", f"Averaging the public opponent encoding across six roster orderings scored {r['publicrosterensemble']:.2%} on 128 matched games, against {r['incumbent']:.2%} for the same planner using alphabetical slots. [Forecast accuracy](../sketch5-mb-roster-order-forecast/README.md) · [Full-game comparison and team matrix](../sketch5-mb-roster-order-forecast/full-games.md)"]
        adjusted = read("roster-order-forecast", "adjusted-forecast.json")["metrics"]
        md += ["", f"With the deployed learned reply correction, the same change raised exact opposing-order accuracy from {adjusted[2]:.2%} to {adjusted[3]:.2%}. [Paired public predictions](../sketch5-mb-roster-order-forecast/adjusted-forecast.md) · [Turns where knowing the reply changed play](../sketch5-mb-roster-order-forecast/decision-relevance.md) · [Two complete paired replays](../sketch5-mb-roster-order-forecast/replay-examples.md)"]
    if "wide-partner-credit" in new_studies:
        wide = new_studies["wide-partner-credit"]["paired"]
        coverage, partner = wide["coverage_joint"], wide["partner_wide"]
        md += ["", f"At 4,096 terminal outcomes per training arm, moving the joint head from 128 boards to 512 changed full-game score by {100*coverage['delta']:+.2f} points. On the 512-board fit, adding the partner interaction changed score by {100*partner['delta']:+.2f} points versus the additive head. [Paired intervals, team lineups and league decision](../sketch5-mb-wide-partner-credit/README.md)"]
        if (directory("wide-partner-credit")/"credit-reliability.md").exists():
            md += ["", "[Which partner-dependent preferences repeated on new simulator draws](../sketch5-mb-wide-partner-credit/credit-reliability.md)"]
    if "belief-training-factorial" in new_studies:
        f=new_studies["belief-training-factorial"]
        md+=["",f"On a fresh 128-game panel, training the auxiliary forecast loss with its input masked scored {f['scores']['auxiliarylossonlyppo']:.2%}. Using the forecast as input without its auxiliary loss scored {f['scores']['forecastinputonlyppo']:.2%}. The full belief model scored {f['scores']['beliefactionppo']:.2%} and terminal PPO scored {f['scores']['searchterminalppo']:.2%}. [Full training factorial and matched uncertainty](../sketch5-mb-belief-training-factorial/README.md)"]
    if "forecast-joint-credit" in new_studies:
        g=new_studies["forecast-joint-credit"]["scores"]
        md+=["",f"Attaching threat forecasts to individual allied actions in the all-actions policy update scored {g['maskedjointcredit']:.2%} with masked threat features, {g['neuraljointcredit']:.2%} with neural predictions, and {g['legaljointcredit']:.2%} with the incumbent's legal predictions. [Matched terminal credit and full games](../sketch5-mb-forecast-joint-credit/README.md)"]
    mask_status=data.ROOT/"runs/sketch5-mb-belief-input-ablation/diagnostic.status"
    if mask_status.exists() and int(mask_status.read_text())==0:
        mask=read("belief-input-ablation","comparison.json")
        codes["belief-input-ablation"]={"diagnostic":0}
        md+=["",f"At identical trained belief-PPO weights, the live forecast scored {mask['scores']['beliefactionppo']:.2%} on the selection games. Replacing its actor input with the fitting-set mean scored {mask['scores']['fitting_mean']:.2%} and changed {mask['paired']['fitting_mean']['changed']} of 128 complete game transcripts. [Input ablation, both directions of changed results and all fixtures](../sketch5-mb-belief-input-ablation/README.md)"]
    strategic_status=data.ROOT/"runs/sketch5-mb-simultaneous-response/diagnostic.status"
    if strategic_status.exists() and int(strategic_status.read_text())==0:
        strategic=read("simultaneous-response","branches.json")["metrics"]
        codes["simultaneous-response"]={"diagnostic":0}
        md+=["",f"Within the original eight-world budget, allowing the opposing reply distribution to respond to our mixed policy changed {strategic['changed']['mean']:.2%} of greedy allied moves on the four-command diagnostic. Its paired win-score change was {100*strategic['strategic_minus_fixed']['mean']:+.2f} points relative to fixed reply probabilities on identical simulations. [Simultaneous-response experiment](../sketch5-mb-simultaneous-response/README.md)"]
    if "residual-reply-ppo" in new_studies:
        r=read("residual-reply-ppo","decision.json")
        md+=["",f"On the same public positions, correcting the incumbent's legal reply distribution changed negative log likelihood from {r['loss'][0]:.3f} to {r['loss'][1]:.3f}. Direct neural prediction scored {r['loss'][2]:.3f}. [Forecast and gameplay comparison](../sketch5-mb-residual-reply-ppo/README.md)"]
    if "confident-joint-correction" in new_studies:
        d=new_studies["confident-joint-correction"]["scores"]
        md+=["",f"On 64 new roster pairings in both directions, correcting high-margin search choices with individual move values scored {d['confidentadd']:.2%}, adding the partner interaction scored {d['confidentpair']:.2%}, and the incumbent scored {d['incumbent']:.2%}. [Fresh full games and all team assignments](../sketch5-mb-confident-joint-correction/README.md)"]
    md+=["","The paired terminal branches borrow the credit-assignment idea of varying one ally’s command while holding the other fixed. Our deployed actor controls both Pokémon. Training a public actor from a better-informed teacher also has precedent in simulator-based imitation learning. [Counterfactual Multi-Agent Policy Gradients](https://arxiv.org/abs/1705.08926) · [Learning by Cheating](https://proceedings.mlr.press/v100/chen20a.html)",
        "","[Exact training and evaluation team matrix, seeds, and submitted fours](../sketch5-mb-contextual-reply-learning/team-matrices.json) · [All league experiments](README.md)"]
    if (dest/"onpolicy-search-credit.md").exists():
        md[2:2]=["[Newest joint training, paired PPO and transformer comparisons](onpolicy-search-credit.md)", ""]
    if (dest/"joint-sampling.md").exists():
        md[2:2]=["[Training both heads on turns where their choices interact](joint-sampling.md)", ""]
    if (dest/"rollout-precision-and-beliefs.md").exists():
        md[2:2]=["[Joint training at a fixed rollout budget, shared heads and hidden-stat experiments](rollout-precision-and-beliefs.md)", ""]
    if (dest/"staged-joint-training.md").exists():
        md[2:2]=["[Staged joint training and terminal move values](staged-joint-training.md)", ""]
    (dest/"joint-training.md").write_text("\n".join(md)+"\n")
    league.v1.save(dest/"joint-training.json",dict(status=codes,scores={a:s["weighted_score"] for a,s in scores.items()},
        against_context=paired,highest_screen=best,confirmation=confirmed,target_met=target))
    print("\n".join(md),flush=True)


if __name__=="__main__":main()

