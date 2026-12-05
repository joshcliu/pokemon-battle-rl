"""Report what training our allied commands together changed at actual disagreements."""
import mb_own_joint_improvement as study
import report_mb_contextual_replies as fmt


def main():
    r=study.data.read(study.OUT/"validation.json")
    s=study.data.read(study.OUT/"verified.json")["results"]
    assert set(s)==set(r["promoted"])
    assert all(int((study.RUN/(k+".status")).read_text())==0 for k in ("fit","screen"))
    md=["# Counterfactual training for our own two allied moves","",
        "The two actors start with the same contextual battle transformer and learned opponent-response search. They reuse the actual games where changing the response model changed our joint move. Each alternative was assigned six matched terminal continuations. Both actors optimize the expected measured win under their own distribution over those alternatives, with a KL penalty toward the incumbent.",
        "",f"Training had {r['unique_fit_boards']} distinct boards. In {r['complete_fit']} of them all four crossed orders were measured and present in the eight-command search shortlist. Validation had {r['unique_validation_boards']} boards from {r['validation_matchups']} matchups, including {r['complete_validation']} complete four-order comparisons. On other training boards the interaction receives no gradient.",
        "","| Actor update | Change in held-out branch win score, points [paired 95%] |","|---|---:|"]
    labels={"owndirectadd":"Shared per-ally values","owndirectjoint":"Shared values plus trained partner interaction","interaction_minus_additive":"Interaction minus per-ally values"}
    for key,title in labels.items():
        m=r["metrics"][key];lo,hi=m["interval"]
        md.append(f"| {title} | {fmt.points(m['delta'])} [{fmt.points(lo)}, {fmt.points(hi)}] |")
    md+=["","Validation constrains each decision to alternatives with measured terminal outcomes. The incumbent uses the learned-reply planner. These estimates apply to disagreements and depend on the original contextual policy for the remainder of each branch."]
    if not s:md+=["","Neither policy met the prespecified two-point gain and positive lower confidence bound for full-game evaluation."]
    for arm,item in s.items():
        v=item["screen"];assert v["games"]==640
        md+=["",f"{labels[arm]} qualified and scored {fmt.percent(v['weighted_score'])} across 640 full games. Its paired change from the incumbent was {fmt.difference(v['against_incumbent'])} points."]
        if item["confirmation"]:md+=["",f"Its independent 1,280-game confirmation score was {fmt.percent(item['confirmation']['weighted_score'])}."]
    md+=["","[Fixed policy-gradient procedure](protocol.md) · [Held-out choices, matchup clusters and intervals](validation.json) · [Full-game results for qualifying arms](verified.json) · [Exact team matrix](../sketch5-mb-contextual-reply-learning/team-matrices.json)"]
    (study.OUT/"README.md").write_text("\n".join(md)+"\n");print("\n".join(md),flush=True)


if __name__=="__main__":main()

