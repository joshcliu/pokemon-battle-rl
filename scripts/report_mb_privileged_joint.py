"""Report whether our public-state actor learned the privileged teacher's joint decisions."""
import numpy as np
import train_mb_privileged_joint as train
import report_mb_contextual_replies as fm

s=train.study


def main():
    status={stage:int((s.RUN/(stage+".status")).read_text()) for stage in ("smoke","collect","fit","score")}
    assert set(status.values())=={0}
    select=s.data.read(s.OUT/"selection.json");results=s.data.read(s.OUT/"verified.json")["results"]
    assert set(results)==set(select["promoted"])
    fits=[s.data.read(train.filename(k)) for k in s.data.SEEDS]
    f=fits[0];points=select["scores"];lo,hi=select["teacher_paired_95"]
    md=["# Can a public policy learn our informed planner’s joint moves?","",
        f"On 32 matched validation games per policy, the public player scored {fm.percent(points[0])} and the training-only teacher scored {fm.percent(points[1])}. The teacher’s advantage was {fm.points(select['teacher_delta'])} points [{fm.points(lo)}, {fm.points(hi)}]. Each training and validation matchup generated both public and teacher trajectories from the same native preview and random seed.",
        "",f"Training used {f['fitting_rows']:,} distinct labeled decisions, of which {f['fitting_cycle_rows']:,} had a shortlist allowing an ally interaction to be identified. The held-out public trajectories contributed {f['evaluation_rows']:,} boards, including {f['evaluation_cycle_rows']:,} with such a shortlist. Both students see the same public search features. Only the paired student fits the extra part of the forecast that requires knowing both commands jointly.",
        "","| Public student | Change in teacher-assessed win probability, points | Choices changed | Full-game league score |",
        "|---|---:|---:|---:|"]
    for a,title in zip(s.ARMS,("Separate allied move embeddings","Additional partner interaction"),strict=True):
        metrics=[g["validation"][a] for g in fits]
        full=results.get(a);score=fm.percent(full["screen"]["weighted_score"]) if full else "Below promotion threshold"
        md.append(f"| {title} | {fm.points(select['gains'][a])} | {fm.percent(np.mean([r['change_rate'] for r in metrics]))} | {score} |")
        if full:assert full["screen"]["games"]==640
    md+=["","Teacher-assessed probability is a three-turn model forecast. A measured full-game win rate requires a separate league screen. The students only receive information visible before the two players choose their orders."]
    for a,r in results.items():
        d=r["screen"]["against_public"]
        md+=["",f"{a} changed the full-game score by {fm.difference(d)} points relative to the original public actor."]
        if r["confirmation"]:md+=["",f"Independent confirmation scored {fm.percent(r['confirmation']['weighted_score'])}."]
    md+=["","[Protocol](protocol.md) · [Exact teams, both native fours and trajectories](data.json) · [Validation and selection](selection.json) · [Verified league scores](verified.json)"]
    (s.OUT/"README.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":main()

