"""Summarize selection on training rosters and the separately paired development score."""
import mb_reply_decode as trial
import report_mb_contextual_replies as fmt

data=trial.data
names={"learnedreply":"Independent samples","modalreply":"Most probable legal pair","stratifiedreply":"Six probability strata"}


def main():
    s=data.read(trial.OUT/"selection.json");r=data.read(trial.OUT/"verified.json")
    assert all(int((trial.RUN/(stage+".status")).read_text())==0 for stage in ("select","score"))
    assert len(s["fixtures"])==128 and r["selected"]==s["selected"]
    md=["# How should search sample an opposing move pair?","",
        "Every variant uses the same learned opponent model, six model-assigned worlds, two heuristic worlds and three simulated turns. The selection panel used 128 complete games per variant on 64 training-validation matchups. Both sides used their original native four.",
        "","| Decoder | Weighted selection score | Change from independent samples, points [95%] |","|---|---:|---:|"]
    baseline=s["scores"]["learnedreply"]
    for arm in names:
        score=s["scores"][arm]
        delta="Reference"
        if arm!="learnedreply":
            lo,hi=s["paired_95"][arm]
            delta=f"{fmt.points(score-baseline)} [{fmt.points(lo)}, {fmt.points(hi)}]"
        md.append(f"| {names[arm]} | {fmt.percent(score)} | {delta} |")
    if r["screen"]:
        w=r["screen"];assert w["games"]==640
        md+=["",f"{names[s['selected']]} advanced under the one-point selection rule and scored **{fmt.percent(w['weighted_score'])}** on the separate 640-game frozen league. Its paired change from ordinary sampling on those games was {fmt.difference(w['against_mechanics'])} points."]
    else:md+=["","Neither alternative passed the one-point selection rule for league evaluation."]
    if r["confirmation"]:md+=["",f"The separate 1,280-game confirmation score was {fmt.percent(r['confirmation']['weighted_score'])}."]
    md+=["","[Prespecified selection rule](protocol.md) · [Validation team matrix and wins](selection.json) · [Verified league result](verified.json) · [Exact league teams and lineups](../sketch5-mb-contextual-reply-learning/team-matrices.json)"]
    (trial.OUT/"README.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":main()

