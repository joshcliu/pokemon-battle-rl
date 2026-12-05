"""Write a short interpretation of the matched joint-training comparisons."""
import numpy as np

import eval_mb_onpolicy_final_critic as ac
import mb_two_sided_slot_symmetry as two
import mb_matchup_ppo_router as router

data=ac.data
s=ac.s


def get(folder,key):
    return data.read(folder/(key+".json"))


def ci(d):
    lo,hi=d["interval"]
    return f"{100*d['delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]"


def link(folder,file,title):
    return f"[{title}](../{folder.name}/{file})"


def main():
    league=data.ROOT/"results/sketch5-mb-seventy"
    sym=ac.study.symmetry.OUT
    base=get(sym,"verified")["screen"]
    ag=get(ac.OUT,"selection")
    va=get(ac.OUT,"verified")
    table=get(s.OUT,"selection")
    branches=get(s.OUT,"branches")["results"]
    tgt=get(data.ROOT/"results/sketch5-mb-verified-partner-reversals","terminal")["stats"]["held"]
    labels=get(s.OUT,"terminal-credit")["summary"]
    cal=get(ac.OUT,"critic-calibration")["summary"]["all"]
    gradient=get(ac.OUT,"gradient-audit")["results"]
    fc=get(two.OUT,"forecast")
    both=get(two.OUT,"selection")
    v2=get(two.OUT,"verified")
    rel=ag["paired"][ac.study.ARMS[1]+"/"+ac.study.ARMS[0]]
    result=ag["scores"]
    md=["# What helped the joint Pokémon policy?","",
        f"The slot-averaged PPO proposer scored **{base['weighted_score']:.2%}** on the 640 frozen full games. It won {base['wins']} games. The harder two champions carry 65% of the league weight. The 128-game panels below are for model selection. The 70% goal requires both the frozen 640-game panel and a separate 1,280-game check.","",
        "## Training both Pokémon's move together","",
        "A decision is an ordered pair of legal commands. Protect plus an attack, a switch plus the same attack, and two attacks aimed at one target are separate actions scored by the same transformer. Native BC picks the four Pokémon before turn one. The actor proposes joint commands and the planner simulates eight candidates across eight possible worlds and three turns.","",
        f"Each of the four checkpoint seeds played 192 full fitting games per learner. The two arms used the same starting policy and terminal win/draw/loss reward. In one arm the critic could update the final transformer block used by the actor. In the control the critic trained its own output head on detached state features. On 128 new complete games the fixed policy scored {result[ac.study.BASE]:.2%}, the detached learner {result[ac.study.ARMS[0]]:.2%}, and the shared learner {result[ac.study.ARMS[1]]:.2%}. Sharing changed score by **{ci(rel)}**. "+link(ac.OUT,"README.md","PPO results and training curves"),"",
        f"On {cal['games']} of the same held-out fixed-policy games, Brier error averaged {cal['means']['Initial search probability']:.4f} for the initial search forecast, {cal['means']['Detached critic']:.4f} for the detached critic and {cal['means']['Shared critic']:.4f} for the shared critic. Lower error means better win probabilities under the fixed continuation. "+link(ac.OUT,"critic-calibration.md","Same-board critic comparison")]
    for u in (2,3):
        r=[b for a in gradient if a["update"]==u for b in a["rows"] if b["cosine"] is not None]
        md+=["",f"Before update {u}, the value gradient had a median norm of {np.median([b['ratio'] for b in r]):.2f} times the policy gradient on their common transformer block. Their inner products were negative in {sum(b['cosine']<0 for b in r)} of {len(r)} minibatches. "+link(ac.OUT,"gradient-audit.md","Per-update gradient audit")]
    repdir=data.ROOT/"results/sketch5-mb-joint-actor-replication"
    if (repdir/"audit.json").exists():
        rep=get(repdir,"selection")["panels"]
        md+=["",f"A third panel of 256 games per policy estimated a change of {ci(rep['replication'])} from deploying the frozen joint PPO actor. Across all 512 selection games the change was {ci(rep['pooled'])}. "+link(repdir,"README.md","Independent replication and league decision")]
    parts=data.ROOT/"results/sketch5-mb-final-actor-components"
    if (parts/"audit.json").exists():
        rates=get(parts,"selection")["scores"]
        md+=["",f"Fielding the public correction alone scored {rates['onlypublicfinalppo']:.2%}, the transformer correction alone {rates['onlytransformerfinalppo']:.2%}, and both corrections {rates['sharedfinalcritic']:.2%} on identical full games. "+link(parts,"README.md","Separate and combined policy components")]
    credit=data.ROOT/"results/sketch5-mb-action-value-credit"
    if (credit/"audit.json").exists():
        trial=get(credit,"selection")
        diff=trial["paired"]["actioncreditfinalppo/statecreditfinalppo"]
        n=get(credit,"critics")["decisions"]
        md+=["",f"Pooling {n:,} logged joint actions from 768 fitting games allowed a training-only critic to estimate returns for each candidate. The action-conditioned actor scored {trial['scores']['actioncreditfinalppo']:.2%}, the state-only actor {trial['scores']['statecreditfinalppo']:.2%}, and the unchanged search player {trial['scores']['symmetricbattleppo']:.2%} on the same 128 games. The action-conditioned change was {ci(diff)}. "+link(credit,"README.md","Cross-fitted credit assignment and exact teams")]
        md+=["","The training target combines a win estimate for each legal action with a propensity-weighted correction for the one actually taken. We cap that weight and use logged full-game continuation returns. The original contextual-bandit estimator motivates the correction. [Dudík, Langford and Li, 2011](https://icml.cc/2011/papers/554_icmlpaper.pdf)"]
        if (credit/"held-credit.json").exists():
            b=get(credit,"held-credit")["summary"]["uniform"]["teacher"]
            low,high=b["interval"]
            md+=["",f"On 48 separate uniformly sampled held-out positions, taking the action critic's preferred command changed native terminal win score by {100*b['mean']:+.2f} points [{100*low:+.2f}, {100*high:+.2f}]. "+link(credit,"held-credit.md","Matched three-command terminal check")]
    for folder in (ac.OUT,repdir,parts,credit):
        if (folder/"verified.json").exists():
            record=get(folder,"verified")
            if record["screen"]:
                md+=["",f"The promoted player scored {record['screen']['weighted_score']:.2%} on the 640-game league. "+link(folder,"README.md","Verification report")]
            if record["confirmation"]:
                md+=["",f"The separate confirmation score was {record['confirmation']['weighted_score']:.2%} over 1,280 games."]
    follow=data.ROOT/"results/sketch5-mb-actor-first-joint-ppo"
    if (follow/"audit.json").exists():
        fg=get(follow,"selection")
        diff=fg["paired"]["projectedjointppo/cappedjointppo"]
        md+=["",f"Replaying the third update reproduced all four ordinary checkpoints bit for bit. Capping the critic gradient scored {fg['scores']['cappedjointppo']:.2%} on 128 further games. Capping and projecting it scored {fg['scores']['projectedjointppo']:.2%}, a change of {ci(diff)} relative to capping alone. Ordinary PPO scored {fg['scores']['sharedfinalcritic']:.2%} on the same games. "+link(follow,"README.md","Controlled gradient test")]
    if (ac.OUT/"actor-components.json").exists():
        split=get(ac.OUT,"actor-components")
        public=split["counts"]["public"]
        md+=["",f"The public ten-feature correction alone chose the same move as the full shared PPO scorer on {public['boards']-public['different_shared']} of {public['boards']} held-out decisions. The detached and shared critics produced identical complete transcripts on {split['same_transcript']} of 128 fixtures. "+link(ac.OUT,"actor-components.md","Action-level components")]
    md+=["","## Where the credit signal comes from","",
        f"With 160 fitting positions per arm, teaching PPO on turns flagged as partner-sensitive scored {table['scores'][s.TARGETED]:.2%}. Uniform-turn PPO scored {table['scores'][s.UNIFORM]:.2%}, and their fixed policy scored {table['scores'][s.PARENT]:.2%} on that same 128-game panel. Of {tgt['boards']} held-out strict partner reversals claimed by search, both preferences reappeared in terminal results on {tgt['both']}, and {tgt['ties']} had a tied margin. "+link(s.OUT,"README.md","Matched terminal-return training"),"",
        f"On random held-out decisions, choosing among three commands with three real continuations and checking with three independent continuations improved branch score by {100*branches['uniform']['split_gain']['mean']:.2f} points. On targeted decisions it improved by {100*branches['targeted']['split_gain']['mean']:.2f} points. On {labels['uniform']['silent']} of 48 random boards, all three orders led to the same result under each of six matched random seeds. Maintaining broad on-policy coverage matters when the actor is expected to play a whole game. "+link(s.OUT,"terminal-credit.md","Outcome variation by number of rollouts"),"",
        "In one matched replay, MB215 faced MB339. Replacing the opening Sludge Wave with a switch to Tsareena, keeping the partner's Muddy Water and returning control to the incumbent, flipped that seeded loss into a win. In another, replacing Double-Edge with Protect turned a win into a loss. "+link(s.OUT,"matched-replays.md","Four replay interventions"),"",
        "## Learning what the other side will do","",
        f"Averaging opposing active-slot labels and roster rotations changed supported opponent log loss from {fc['metrics']['native']['nll']:.4f} to {fc['metrics']['twentyfour']['nll']:.4f} across 996 decisions. Exact joint accuracy moved from {fc['metrics']['native']['accuracy']:.2%} to {fc['metrics']['twentyfour']['accuracy']:.2%}. "+link(two.OUT,"forecast.md","Opponent forecast audit")]
    if fc["selected"]:
        d=both["paired"]["interaction"]
        md+=["",f"In full games the interaction between averaging our allied proposals and averaging the opponent forecast was {ci(d)}. "+link(two.OUT,"README.md","Full 2 × 2 on the same team pairs")]
    if v2["screen"]:md+=["",f"The promoted two-sided experiment scored {v2['screen']['weighted_score']:.2%} on the 640 frozen games."]
    rr=get(router.OUT,"selection")["scores"]
    md+=["",f"Choosing an entire planner from the matchup at the opening scored {rr[router.PPO]:.2%} with clipped PPO and {rr[router.RIDGE]:.2%} with ridge regression, against {rr[router.NEW]:.2%} for the stronger fixed player on its own selection panel. "+link(router.OUT,"README.md","Opening selector control"),"",
        "## How to use these results","",
        "Keep the complete joint command as the unit of action. Use full games from preview for the PPO data distribution. When collecting extra credit for an ambiguous turn, compare the incumbent order with a one-partner change and a two-partner change on matched randomness. Hold out fresh random draws for the value target and fresh team pairings for the actual promotion decision. More training positions and more repeats per position are separate budget choices.","",
        link(ac.OUT,"team-matrix.md","All 128 current evaluation fixtures and native fours")+" · "+link(s.OUT,"team-matrix.md","Earlier 128-game team matrix")+" · [640-game league pairings, rosters and opponent weights](../sketch5-mb-benchmark-league/README.md) · [Complete league leaderboard](joint-training.md)"]
    if (repdir/"audit.json").exists():
        pool=get(repdir,"selection")["panels"]["pooled"]
        check=get(repdir,"selection")["panels"]["replication"]
        md[2:2]=[
            f"Keep the joint PPO proposer and compare complete legal move pairs in search. The new end-to-end PPO actor changed weighted score on 512 full games by **{ci(pool)}** versus the fixed player. The independent 256-game replication estimated **{ci(check)}**. These measurements give us no reliable advantage from deploying the new actor.",
            "", "[Paired confidence-interval figure](joint-training-intervals.png)", ""]
    override=data.ROOT/"results/sketch5-mb-terminal-override"
    if (override/"against-slot-average.json").exists():
        v=get(override,"verified")["screen"]
        d=get(override,"against-slot-average")
        lo,hi=d["paired_95_ci"]
        md[2:2]=[f"The transformer trained to choose between search and shared PPO on real counterfactual outcomes scored **{v['weighted_score']:.2%}** on 640 frozen league games. It won {v['wins']}, a paired weighted gain of {100*d['weighted_delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}] over the slot-averaged proposer. The earlier shared-PPO results below describe always executing PPO's own choice. "+link(override,"README.md","Selector and controlled comparisons")+" · "+link(override,"repeatability.md","Repeated native outcomes")+" · "+link(override,"frozen-team-matrix.md","Exact 640-game team and result matrix"),""]
    aug=data.ROOT/"results/sketch5-mb-augmented-joint-actor"
    if (aug/"verified.json").exists():
        r=get(aug,"selection")
        md[4:4]=[f"The native-trained selector scored {r['scores']['jointterminaloverride']:.2%} on a further 128 games. Training and scoring with all four equivalent slot encodings scored {r['scores']['averageaugmentedoverride']:.2%}. "+link(aug,"README.md","Full training-by-decoding factorial"),""]
    option=data.ROOT/"results/sketch5-mb-two-turn-joint-option"
    if (option/"decision.json").exists():
        q=get(option,"decision")
        lo,hi=q["ci"][4]
        md[6:6]=[f"Letting PPO control the rest of the current and the following turn changed {q['counts']['scores_changed']} of {q['new_battles']:,} native outcomes relative to a single-order override. Offering the longer option alongside both original choices changed independently scored branch gains by {100*q['change'][4]:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]. "+link(option,"README.md","Two-turn counterfactuals")+" · "+link(override,"selector-intervals.png","Full-game paired comparison figure"),""]
    corrected=data.ROOT/"results/sketch5-mb-fallen-allies"
    if (corrected/"against-selector.json").exists():
        r=get(corrected,"verified")["screen"]
        d=get(corrected,"against-selector")
        lo,hi=d["paired_95_ci"]
        md[2:2]=[f"Restoring public knockout history to the search simulator produced {r['wins']} wins in 640 games and a weighted score of **{r['weighted_score']:.2%}**. Paired against the same PPO selector with the old simulator, the change was {100*d['weighted_delta']:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]. The actor weights and search budget were identical. "+link(corrected,"frozen-team-matrix.md","Exact teams, native fours and outcomes")+" · "+link(corrected,"replays.md","Single-turn replay evidence"),""]
    learned=data.ROOT/"results/sketch5-mb-coupled-shortlist-choice"
    if (learned/"verified.json").exists():
        r=get(learned,"selection")
        d=r["paired"]["coupledshortlistchoice/independentshortlistchoice"]
        detail=f"On 128 fresh full games, jointly optimizing the two policy heads scored **{r['scores']['coupledshortlistchoice']:.2%}**, separate training scored **{r['scores']['independentshortlistchoice']:.2%}**, and the corrected search incumbent scored **{r['scores']['nativefallencounter']:.2%}**. The paired effect of coupling was {ci(d)}. Both heads trained on terminal counterfactuals above a frozen PPO transformer."
        md[2:2]=[detail+" "+link(learned,"README.md","Controlled joint training")+" · "+link(learned,"held-decisions.md","Same-board chooser diagnostic")+" · "+link(learned,"team-matrix.md","All fixtures and teams"),""]
        if (learned/"first-override.json").exists():
            groups=get(learned,"first-override")["groups"]
            w=groups["worsened"]
            md[4:4]=[f"For the same separately trained proposer, replacing search with the learned chooser worsened {w['games']} game outcomes. On {w['first_reproduced']} of those fixtures, executing only the first different move and immediately returning to the search player was sufficient to reproduce the worse outcome. "+link(learned,"first-override.md","Matched interventions, moves and opponents"),""]
    guided=data.ROOT/"results/sketch5-mb-search-guided-heads"
    if (guided/"replication.json").exists():
        r=get(guided,"replication")
        trial=get(guided,"selection")
        diff=trial["paired"]["jointproposerwithsearch/replicatedseparateproposer"]
        md[2:2]=[f"Across two matched panels totaling {r['fixtures']} games per player, the separately learned proposer changed the score by {ci(r)} relative to the unchanged proposer with search deciding. On the independent panel, jointly versus separately training the proposer changed the score by {ci(diff)} with the same search selector. "+link(guided,"replication.md","Independent replication and pooled estimates")+" · "+link(guided,"README.md","Controlled final-move authority"),""]
    current=data.ROOT/"results/sketch5-mb-coupled-executed-moves"
    if (league/"onpolicy-search-credit.md").exists():
        decision=get(current,"selection")
        pair=decision["scores"]["coupledexecutedheads"]
        separate=decision["scores"]["separateexecutedheads"]
        delta=decision["paired"]["coupledexecutedheads/separateexecutedheads"]
        md[2:2]=[f"With real search fallbacks and matched native outcomes, the jointly trained proposer and conditional selector scored **{pair:.2%}** on 128 full games. Separately fitting the two heads scored **{separate:.2%}**. The paired difference was {ci(delta)}. [Full comparison, PPO ablations and frozen follow-up](onpolicy-search-credit.md)", ""]
    if (league/"joint-sampling.md").exists():
        md[2:2]=["[Full-game test of sampling for the proposer and final selector](joint-sampling.md)", ""]
    if (league/"rollout-precision-and-beliefs.md").exists():
        md[2:2]=["[Joint training at a fixed rollout budget, shared heads and hidden-stat experiments](rollout-precision-and-beliefs.md)", ""]
    if (league/"staged-joint-training.md").exists():
        md[2:2]=["[Staged joint training and terminal move values](staged-joint-training.md)", ""]
    (league/"joint-training-findings.md").write_text("\n".join(md)+"\n")


if __name__=="__main__":
    main()

