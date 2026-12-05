"""Report the interaction between full-game updates to the allied and opposing policies."""
import mb_joint_policy_calibration as study
import report_mb_contextual_replies as fmt


def main():
    s=study.data.read(study.OUT/"factorial.json");r=study.data.read(study.OUT/"verified.json")
    recovered=(study.OUT/"training-recovery.json").exists()
    stages=("smoke","train-recovered","screen-recovered") if recovered else ("smoke","train","screen")
    assert all(int((study.RUN/(k+".status")).read_text())==0 for k in stages)
    assert len(s["fixtures"])==128 and bool(r["screen"])==s["promoted"]
    labels=("Incumbent","Change allied prior only","Change opposing replies only","Change both")
    md=["# Joint policy calibration from full-game wins","",
        "Three generations of episodic policy search adjusted two settings. One scales the transformer’s contribution to the ranking of our allied commands. The other scales the learned correction to opposing move probabilities. Each generation evaluated eight settings on 32 common fitting matchups. All rewards were terminal battle outcomes. A separate validation panel tested which setting accounted for the change.",
        "","| Validation policy | Allied scale | Opposing scale | Weighted win score |","|---|---:|---:|---:|"]
    for name,(a,b),score in zip(labels,s["settings"],s["weighted"],strict=True):
        md.append(f"| {name} | {a:.3f} | {b:.3f} | {fmt.percent(score)} |")
    md+=["","| Contrast | Change in percentage points [paired 95%] |","|---|---:|"]
    for key,title in (("allied_only","Allied change"),("opposing_only","Opposing change"),("both","Both changes"),("interaction","Both minus the sum of separate gains")):
        c=s["contrasts"][key];lo,hi=c["paired_95"]
        md.append(f"| {title} | {fmt.points(c['delta'])} [{fmt.points(lo)}, {fmt.points(hi)}] |")
    md+=["","The validation comparison covers 64 roster-disjoint matchups and two fresh simulator seeds per matchup. Uncertainty resamples whole matchups within each opponent."]
    if r["screen"]:
        v=r["screen"];assert v["games"]==640
        md+=["",f"The jointly selected policy advanced and scored **{fmt.percent(v['weighted_score'])}** on the separate 640-game development league. Its paired difference from the (1, 1) incumbent was {fmt.difference(v['against_mechanics'])} points."]
    else:md+=["","The jointly selected settings did not reach the one-point validation threshold for a league screen."]
    if r["confirmation"]:md+=["",f"The independent 1,280-game confirmation score was {fmt.percent(r['confirmation']['weighted_score'])}."]
    if recovered:
        log=study.RUN/"fitting-double-pass.jsonl"
        n=len(log.read_text().splitlines()) if log.exists() else 0
        md+=["",f"Fitting resumed after a simulated BC continuation proposed two incompatible passes. The existing planner fallback handled {n} such forecast requests during the resumed run. Completed games were retained. The league evaluator uses the original frozen opponents. [Recovery record](training-recovery.json)"]
    md+=["","[Fixed training design](protocol.md) · [Validation team matrix, seeds and paired results](factorial.json) · [League result](verified.json) · [Development teams and lineups](../sketch5-mb-contextual-reply-learning/team-matrices.json)"]
    (study.OUT/"README.md").write_text("\n".join(md)+"\n");print("\n".join(md),flush=True)


if __name__=="__main__":main()

