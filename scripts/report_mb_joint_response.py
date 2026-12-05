"""Review matched full games with and without within-turn opponent move dependence."""
import numpy as np

import eval_mb_joint_response as test
import report_mb_contextual_replies as report

data=test.data
pair=test.pair
ev=test.ev


def main():
    models=[data.read(pair.checkpoint(s)) for s in data.SEEDS]
    candidates={a:data.read(pair.OUT/f"{a}.json") for a in test.MODES}
    reference=data.read(data.OUT/"verified-learnedreply.json")["screen"]
    for a,r in candidates.items():
        assert r["screen"]["games"]==640 and bool(r["confirmation"])==(r["screen"]["weighted_score"]>=.7)
        for s in data.SEEDS:test.version(a,s)
    contrast=ev.evaluation.compare(ev.evaluation.label("jointmarginal"),ev.evaluation.label("jointconditional"),"screen",list(data.SEEDS))
    status={s:int((pair.RUN/(s+".status")).read_text()) for s in ("fit","parity","score-jointconditional","score-jointmarginal")}
    assert not any(status.values())
    data.league.v1.save(pair.OUT/"verified.json",dict(status=status,conditional_minus_marginal=contrast,candidates=candidates,
        predictions={m["seed"]:m["validation"] for m in models},parity=data.read(pair.OUT/"parity.json")))
    position_count=sum(v["n"] for v in models[0]["validation"]["separate"]["by_opponent"].values())
    md=["# Does modeling coordinated replies help us win?","",
        "The candidate uses the same contextual transformer to choose both allied moves. We changed how its search predicts the opposing pair. One model adjusts the second opposing move given the first, allowing it to learn focus fire or Protect with an attack. As a control, we averaged over the first move before sampling the second, keeping the same fitted coefficients and reapplying joint legality.",
        "","| Opposing reply distribution | Held-out joint log loss | Exact-pair prediction | Full-game league score |",
        "|---|---:|---:|---:|"]
    for key,title,r in (("separate","Separate move scores",reference),("conditional","Condition the second move on the first",candidates["jointconditional"]["screen"]),
                        ("marginal","Average over the first move",candidates["jointmarginal"]["screen"])):
        metrics=[m["validation"][key] for m in models]
        md.append(f"| {title} | {np.mean([p['weighted_nll'] for p in metrics]):.4f} | {report.percent(np.mean([p['weighted_top1'] for p in metrics]))} | {report.percent(r['weighted_score'])} |")
    md+=["",f"Across the same 640 full battles, coupling the two moves changed the league score by {report.difference(contrast)} percentage points relative to breaking their dependence. The paired interval resamples reciprocal roster matchups across the four fixed training seeds.",
        f"The predictors saw the same 640 training and validation games. The prediction columns use {position_count} roster-disjoint decisions and average the four trained checkpoints. All three battle policies use the same eight proposals, eight worlds and three turns.",
        "","| Opponent | Separate | Conditional | Averaged | Conditional minus averaged, games improved / regressed |","|---|---:|---:|---:|---:|"]
    for op in data.league.OPPONENTS:
        scores=[reference["per_opponent"][op]["score"]]+[candidates[a]["screen"]["per_opponent"][op]["score"] for a in ("jointconditional","jointmarginal")]
        c=contrast["per_opponent"][op]
        md.append(f"| {op} | "+" | ".join(report.percent(s) for s in scores)+f" | {c['improved']} / {c['regressed']} |")
    promoted=[(a,c["confirmation"]) for a,c in candidates.items() if c["confirmation"]]
    if promoted:
        md.extend(f"{a} reached {report.percent(c['weighted_score'])} on the separate 1,280-game confirmation." for a,c in promoted)
    else:md+=["","Neither challenger reached the 70% screen threshold for independent confirmation."]
    md+=["","[Policy inputs and evaluation protocol](protocol.md) · [Paired results and checkpoint metrics](verified.json) · [Exact teams and both native lineups](../sketch5-mb-contextual-reply-learning/team-matrices.json)"]
    (pair.OUT/"README.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":main()

