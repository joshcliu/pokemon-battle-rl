"""Write a compact report and verify every new joint-training stage on Sketch5."""
from pathlib import Path

import numpy as np

import mb_visited_transformer_data as data


def pct(x):
    return f"{100*x:.2f}%"


def interval(x,limits):
    return f"{100*x:+.2f} ({100*limits[0]:+.2f} to {100*limits[1]:+.2f})"


def result(m):
    return interval(m["estimate"],m["paired_95"])


def main():
    joint=data.league.ROOT/"results/sketch5-mb-seventy"
    offline=data.league.ROOT/"results/sketch5-mb-joint-iql"
    split=data.league.ROOT/"results/sketch5-mb-separated-joint-credit"
    hidden=data.league.ROOT/"results/sketch5-mb-hidden-bench-credit"
    marginal=data.league.ROOT/"results/sketch5-mb-marginal-teacher"
    repeat=data.league.ROOT/"results/sketch5-mb-repeat-joint-rectangles"
    fallback=data.league.ROOT/"results/sketch5-mb-joint-fallback"
    stages={data.NAME:("roots","smoke","terminal","fit","score","verify","teacher","structure","interaction","examples"),
            offline.name:("replay","cache-v2","fit-v2","score-v2","branch-predict","branch-report"),
            split.name:("features","fit","score"), hidden.name:("roots","recover-report")}
    marginal_ready=(marginal/"verified.json").exists() and (data.league.ROOT/"runs"/marginal.name/"score.status").exists()
    if marginal_ready:
        stages[marginal.name]=("fit","score")
    repeat_ready=(repeat/"verified.json").exists() and (data.league.ROOT/"runs"/repeat.name/"terminal.status").exists()
    if repeat_ready:
        stages[repeat.name]=("terminal",)
    fallback_ready=all((data.league.ROOT/"runs"/fallback.name/f"{s}.status").exists() for s in ("score","trace")) and (fallback/"verified.json").exists()
    if fallback_ready:
        stages[fallback.name]=("score","trace")
    statuses={name:{s:int((data.league.ROOT/"runs"/name/f"{s}.status").read_text()) for s in steps} for name,steps in stages.items()}
    assert all(code==0 for v in statuses.values() for code in v.values())
    main_result=data.read(data.OUT/"verified.json")
    iql=data.read(offline/"verified.json")
    decomp=data.read(split/"verified.json")
    interaction=data.read(data.OUT/"interaction-transfer.json")
    teacher=data.read(data.OUT/"teacher.json")
    examples=data.read(data.OUT/"examples.json")
    critic=data.read(offline/"branch-validation.json")["searched"]
    v=main_result["branch_comparison"]["searched"]
    parent=data.read(data.league.OUT/"scores/round2-heuristic-screen-2-3-4-5.json")
    older=data.read(joint/"context-screen.json")["heuristic"]
    labels={"sampledtransformer":"Transformer trained on sampled positions","visitedtransformer":"Transformer trained on deployed positions",
            "jointclone":"Uniform imitation of logged searched moves","jointiql":"Implicit Q-learning",
            "additivecredit":"Separate ally values","interactioncredit":"Separate ally values plus a partner interaction",
            "marginalteacher":"Same deployed-position transformer trained on pooled ally labels",
            "jointsearchonly":"Learned reranking with Carol on fallback decisions","jointfallbackonly":"Carol’s ranking with learned fallback decisions"}
    scores={a:data.read(joint/f"{a}-screen.json")["heuristic"] for a in ("sampledtransformer","visitedtransformer")}
    scores.update(iql["screen"]);scores.update(decomp.get("screen",{}))
    if marginal_ready:
        marginal_result=data.read(marginal/"verified.json")
        scores["marginalteacher"]=marginal_result["screen"]["heuristic"]
    if fallback_ready:
        fallback_result=data.read(fallback/"verified.json")
        scores.update(fallback_result["screen"])
    assert all(s["games"]==640 and list(map(int,s["seeds"]))==list(data.SEEDS) for s in scores.values())
    refs=data.read(joint/"team-matrices.json")
    out=["# Learning the two allies’ commands together","",
        "A joint move specifies both active Pokémon’s commands and targets. All league scores below are full games from native team preview against five frozen opponents. A win scores one point and a draw scores half a point. Each policy uses the same 16 reciprocal matchups, checkpoint seeds 2–5 and 640 battle fixtures.","",
        "| Policy | Weighted win score | Gains over Carol in points, paired 95% interval |",
        "|---|---:|---:|",f"| Carol’s round 2 with search | {pct(parent['weighted_score'])} | Reference |",
        f"| Earlier contextual joint scorer | {pct(older['weighted_score'])} | {interval(older['against_parent']['weighted_delta'],older['against_parent']['paired_95_ci'])} |"]
    for arm,s in scores.items():
        comp=s["against_parent"]
        out.append(f"| {labels[arm]} | {pct(s['weighted_score'])} | {interval(comp['weighted_delta'],comp['paired_95_ci'])} |")
    for arm,s in scores.items():
        if s["weighted_score"]>=.70:
            if arm in ("visitedtransformer","sampledtransformer"):
                confirm=data.read(joint/f"{arm}-confirmation.json")
            elif arm in iql["screen"]:
                confirm=iql["independent_confirmation"][arm]
            elif arm=="marginalteacher":
                confirm=marginal_result["confirmation"]
            elif arm in ("jointsearchonly","jointfallbackonly"):
                confirm=fallback_result["confirmation"][arm]
            else:
                confirm=decomp["confirmation"][arm]
            assert confirm["games"]==1280
            out+=["",f"{labels[arm]} scored {pct(confirm['weighted_score'])} on 1,280 independently paired confirmation games."]
    if all(x["weighted_score"]<.70 for x in scores.values()):
        out+=["","All newly screened candidates scored below the 70% threshold for independent confirmation. The 16 final-reserve teams remain sealed."]
    leader=max([older,*scores.values()],key=lambda s:s["weighted_score"])
    mix=data.read(data.league.OUT/"weights.json")["weights"]
    champs=data.league.OLD
    weight=sum(mix[op] for op in champs)
    easy=sum(mix[op]*leader["per_opponent"][op]["score"] for op in mix if op not in champs)
    hard=(leader["weighted_score"]-easy)/weight
    needed=(.70-easy)/weight
    out+=["",f"The strongest screened policy in this comparison scored {pct(easy/(1-weight))} against the three lighter-weight opponents and {pct(hard)} against the two archived search champions. Keeping its first score fixed, a 70% league score would require {pct(needed)} against the two champions. They account for {100*weight:g}% of the total."]
    if marginal_ready and repeat_ready:
        repeated=data.read(repeat/"verified.json")
        head=marginal_result["screen"]["heuristic"]["against_raw"]
        out+=["","## What I would train next","",
              f"Keep one policy responsible for the complete pair. Use all four combinations when collecting an example of coordination so we can separate a generally strong move from a partner-dependent reversal. With only two finishes per candidate, pooling evidence across partner choices helped the simulator teacher. Applying that pooling to the fitting targets changed the transformer's full-game score by {interval(head['weighted_delta'],head['paired_95_ci'])} points.",
              "",f"Allocate fresh continuations to positions where the two halves of the move comparison disagree, and test the resulting rule on untouched teams. In this study {repeated['boards_with_repeated_reversal']} of 27 rectangles showed a partner reversal that repeated on two independent sets of eight draws. Compare an interaction-enabled learner with the same learner using separate move values, matching the total number of simulator turns and evaluating all five opponents from preview. Keep an unbiased held-out position sample when oversampling rare tactical situations."]
    c=main_result["training_data"];h=main_result["paired_arms"]["heuristic"]
    fitted=[r for s in data.SEEDS for r in data.read(data.OUT/f"visitedtransformer-{s}.json")["training"]]
    in_sample=sum(w*np.mean([r["searched"]["delta"] for r in fitted if r["op"]==op]) for op,w in mix.items())
    out+=["","## Does training on the boards the bot visits help?","",
          f"The final actor transformer block and a joint move head trained for 16 epochs on 192 matchups. One copy learned on boards reached by sampling Carol’s move prior. The other learned on boards reached by Carol’s deployed search. Each board supplied eight joint orders and four terminal returns per order. Training and validation contributed {c['total']:,} labeled entries from {c['new_terminal_games']:,} new battles, {c['archived']:,} archived outcomes and {c['shared_across_paths']:,} outcomes shared on identical boards.",
          "",f"On 40 roster-disjoint boards reached by search, the deployed-position student minus the sampled-position student changed branch win score by {result(v['difference'])} points. In the 640 full games the corresponding difference was {interval(h['weighted_delta'],h['paired_95_ci'])} points. The standalone actor scores were {pct(main_result['league']['sampledtransformer']['actor']['win_score'])} and {pct(main_result['league']['visitedtransformer']['actor']['win_score'])}, respectively.",
          "",f"The deployed-position transformer gained {100*in_sample:+.2f} branch-win points on its own fitting positions and {result(v['visitedtransformer'])} points on held-out positions. It changed Carol’s move on {pct(v['visited_changed']['estimate'])} of held-out decisions. The fitting result reuses the outcomes used to train the network.",
          "","[Training protocol](protocol.md) · [Verified scores and intervals](verified.json)","",
          "## Do we need the interaction between the two moves?",""]
    if fallback_ready:
        f=fallback_result["comparisons"];trace=data.read(fallback/"trace.json")
        c=trace["decisions"];raised=trace["changed"]
        n=sum(c.values())-c["searched"];changed=sum(raised.values())-raised["searched"]
        fx=f["fallback_when_rerank_on"]
        out[-2:-2]=["## Do errors come from ranking joint moves or from fallback decisions?","",
            f"The deployed-position transformer trained only on boards with eight forecasted moves. During play it also chose replacements and other unforecastable moves. Against the same frozen league, turning on learned reranking alone scored {pct(scores['jointsearchonly']['weighted_score'])}. Turning on learned fallbacks alone scored {pct(scores['jointfallbackonly']['weighted_score'])}. Adding the fallback overrides when reranking was already on changed the score by {interval(fx['weighted_delta'],fx['paired_95_ci'])} points.",
            "",f"We traced 40 games chosen without looking at their outcomes and reproduced all original scores and turn counts. The challenger changed {raised['searched']}/{c['searched']} searched decisions and {changed}/{n} fallback decisions along Carol’s trajectories.",
            "","[Four deployment cells](../sketch5-mb-joint-fallback/verified.json) · [Move-by-move replay](../sketch5-mb-joint-fallback/trace.json)",""]
    counts=interaction["counts"]["validation_searched"]
    a=interaction["metrics"]["searched"]["unrestricted_minus_additive"]
    m=decomp["summary"]["validation"]["metrics"]
    out+=[f"The search offered a complete two-by-two rectangle on {counts['positions_with_rectangles']}/40 boards, giving {counts['rectangles']} such rectangles. A teacher chose using two terminal draws and scored on two different draws. Its gain over Carol’s search was {result(teacher['metrics']['searched_all'])} branch-win points. Its gain over separately scoring the two allies’ commands on the same draws was {result(a)} points.",
          "",f"The fitted control learned the part of the outcome correction expressible as a separate score for each ally. A second term learned the residual that depends on their combination. Adding that term changed branch win score by {result(m['interaction_minus_additive'])} points. "+
          ("Both variants qualified for the league screen." if decomp["promote_both"] else "Both variants fell below the prespecified rule for advancing to full games."),
          "",f"A strict partner-dependent reversal in the same direction on both preassigned draw halves occurred on {examples['positions_with_replicated_reversal']}/40 boards, across {examples['replicated_reversal_slot_rectangles']} ally–rectangle combinations."]
    for e in examples["examples"]:
        if e["kind"]=="replicated_teacher_choice" and examples["positions_with_replicated_reversal"]==0:
            y=np.asarray(e["outcomes_parent_then_teacher"])
            left,right=e["state"]["own"]
            out+=["",f"For example, on {e['teams'][0]} versus {e['teams'][1]} on turn {e['state']['turn']}, {left['species']} and {right['species']} played `{e['parent']}` for {y[:,0].sum():g}/4 wins. Changing their order to `{e['teacher']}` gave {y[:,1].sum():g}/4 on the same draws. This illustrates an improved pair. Establishing a partner interaction requires comparing the two crossed orders too."]
        if e["kind"]!="replicated_reversal":
            continue
        names=lambda mons:" and ".join(p["species"] if p else "empty slot" for p in mons)
        out+=["",f"One example was {e['teams'][0]} against {e['teams'][1]} on turn {e['state']['turn']}. {names(e['state']['own'])} faced {names(e['state']['opposing'])}. The following outcomes are wins out of four matched finishes. This example was selected after examining the validation boards.","",
              "| Joint order | Wins |","|---|---:|"]
        for order,y in zip(e["four_orders"],np.asarray(e["outcomes_draws_by_orders"]).T,strict=True):
            out.append(f"| `{order}` | {float(y.sum()):g}/4 |")
    if repeat_ready:
        rr=data.read(repeat/"verified.json")
        d=rr["estimates"]["8"]["joint_minus_additive"]
        assert rr["positions"]==27 and rr["additional_terminal_games"]==1728
        out+=["",f"We then replayed one rectangle per eligible board with **16 additional independent finishes per move**, or 1,728 games. Of {rr['strict_first_half_slot_reversals']} strict reversals on the first eight draws, {rr['repeated_slot_reversals']} repeated on the other eight, across {rr['boards_with_repeated_reversal']}/27 boards. With eight draws to choose and eight to score, the unrestricted joint teacher minus the additive teacher was {result(d)} branch-win points. This panel covers positions whose public search shortlist contained a complete rectangle.",
              "","[Fresh outcomes and repeated reversals](../sketch5-mb-repeat-joint-rectangles/verified.json)"]
        e=rr["example"]
        if e:
            x=np.asarray(e["outcomes"])
            names=lambda group:" and ".join(p["species"] if p else "empty slot" for p in group)
            out+=["",f"On turn {e['turn']} of {e['own']} versus {e['foe']}, {names(e['public_board']['own'])} faced {names(e['public_board']['opposing'])}. The first and second groups use separate continuation seeds.","",
                  "| Joint move | Wins on first eight | Wins on second eight |","|---|---:|---:|"]
            for j,order in enumerate(e["orders"]):
                out.append(f"| `{order}` | {x[:8,j].sum():g}/8 | {x[8:,j].sum():g}/8 |")
    out+=["","[Joint and additive teacher results](interaction-transfer.json) · [Paired examples](examples.json) · [Learned interaction control](../sketch5-mb-separated-joint-credit/validation.json)","",
          "## What did offline RL learn from whole games?",""]
    if marginal_ready:
        m=marginal_result["screen"]["heuristic"]["against_raw"]
        b=marginal_result["branch_validation"]["searched"]["pooled_minus_raw"]
        out[-2:-2]=["## Does pooling the terminal labels improve the transformer?","",
            f"The follow-up changed only the fitting targets on the same 192 deployed-play boards. It pooled each command’s outcomes across partner choices while preserving the joint transformer architecture, initialization, optimizer and search budget. On the 40 diagnostic boards, pooling changed branch score by {result(b)} points. In full games, pooling changed the searched score by {interval(m['weighted_delta'],m['paired_95_ci'])} points relative to training on the raw pair outcomes. The same diagnostic boards motivated this follow-up.",
            "","[Matched transformer ablation](../sketch5-mb-marginal-teacher/verified.json)",""]
    sets=[data.read(offline/f"data-{s}.json") for s in data.SEEDS]
    n=sum(s["counts"]["fitting"]["td_decisions"] for s in sets)
    ac=sum(s["counts"]["fitting"]["actor_decisions"] for s in sets)
    d=iql["iql_minus_clone"]
    out+=[f"The offline critic learned from {n:,} within-game transitions. Its two action-value heads learned terminal win/draw/loss with discount 0.99. A 0.7-expectile state value supplied the baseline. Both actor heads trained on the same {ac:,} logged joint moves and used Carol’s frozen transformer tokens. IQL weighted moves by estimated advantage. The control imitated them uniformly within opponent.",
          "",f"Advantage weighting changed the full-game league score by {interval(d['weighted_delta'],d['paired_95_ci'])} points versus uniform imitation. Given alternative moves on the 40 held-out boards, the critic ranked {pct(critic['within_board_critic_pair_accuracy'])} of {critic['within_board_strict_comparisons']} strictly ordered measured pairs correctly. Picking its largest predicted return changed branch win score by {result(critic['summary']['critic_greedy'])} points versus the searched parent.",
          "","[Offline data and protocol](../sketch5-mb-joint-iql/protocol.md) · [Verified game scores](../sketch5-mb-joint-iql/verified.json) · [Held-out critic predictions](../sketch5-mb-joint-iql/branch-validation.json)"]
    h=data.read(hidden/"results.json")
    hv=data.read(hidden/"verified.json")
    assert hv["report_sha256"]==data.league.v1.filehash(hidden/"results.json") and len(hv["raw_hashes"])==160
    d=h["metrics"]["true_minus_other"]
    mixed=h["metrics"]["true_minus_mixed"]
    assert h["terminal_games"]==640 and len(h["fixtures"])==20
    out+=["","## Does the same public board support different moves?","",
          f"On 20 held-out opening positions the opponent brought the same leads and two different bench Pokémon. Our input, legal orders, search scores and four available moves matched across both worlds. In 640 matched finishes, selecting using two draws from the correct hidden bench versus the other bench changed the branch-win score by {interval(d['gain'],d['paired_95'])} points. Selecting using two draws from the true bench versus one from each possible bench changed it by {interval(mixed['gain'],mixed['paired_95'])} points. Both comparisons score on separate draws. This intervention measures sensitivity to a deliberately changed reserve pair.",
          "","[Exact worlds, orders and terminal results](../sketch5-mb-hidden-bench-credit/results.json) · [Hidden reserve protocol](../sketch5-mb-hidden-bench-credit/protocol.md)","",
          "## Teams and opponents","",
          "Each pair played in both directions against released BC, independent PPO, greedy round 2, the heuristic-search champion and the BC-reply champion. Their weights were 11.67%, 11.67%, 11.67%, 32.50% and 32.50%. All candidates started at native BC preview and used eight candidates, eight simulated worlds and three forecast turns.","",
          ", ".join(f"{a}/{b}" for a,b in refs["screen_offset_1"])+".","",
          "[Every training matchup, seed, seat and lineup](../sketch5-mb-seventy/team-matrices.json) · [Complete league report](../sketch5-mb-seventy/README.md)"]
    (data.OUT/"README.md").write_text("\n".join(out)+"\n")
    data.league.v1.save(data.OUT/"study-status.json",dict(statuses=statuses,hidden_reserve_collector_status=hv["collector_status"],weighted_scores={a:s["weighted_score"] for a,s in scores.items()},
             codes_verified=True,screen_games=640,checkpoint_seeds=list(data.SEEDS)))
    print({a:s["weighted_score"] for a,s in scores.items()},flush=True)


if __name__=="__main__":
    main()

