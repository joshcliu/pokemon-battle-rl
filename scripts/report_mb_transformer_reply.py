"""Report the matched held-out prediction and battle tests for learned reply representations."""
import numpy as np

import eval_mb_transformer_reply as test
import report_mb_contextual_replies as report

data=test.data
tokens=test.tokens
train=test.train
ev=test.ev


def main():
    scores={a:data.read(tokens.OUT/f"verified-{a}.json") for a in train.ARMS}
    parent=data.read(data.OUT/"verified-learnedreply.json")["screen"]
    before=[data.read(data.OUT/f"prediction-{s}.json")["comparison"]["learned"] for s in data.SEEDS]
    pred={a:[data.read(tokens.OUT/f"{a}-{s}.json")["validation"] for s in data.SEEDS] for a in train.ARMS}
    for a,c in scores.items():
        assert c["screen"]["games"]==640 and bool(c["confirmation"])==(c["screen"]["weighted_score"]>=.70)
        for s in data.SEEDS:test.versions(a,s)
    delta=ev.evaluation.compare(ev.evaluation.label("tokenunary"),ev.evaluation.label("tokenjoint"),"screen",list(data.SEEDS))
    status={s:int((tokens.RUN/(s+".status")).read_text()) for s in ("smoke","math-smoke","collect","fit","parity","score-tokenunary","score-tokenjoint")}
    assert all(code==0 for code in status.values())
    parity=data.read(tokens.OUT/"deployment-parity.json")
    assert len(parity)==16 and all(p["max_error"]<3e-5 for p in parity)
    data.league.v1.save(tokens.OUT/"verified.json",dict(status=status,predictions=pred,screen={a:s["screen"] for a,s in scores.items()},
        confirmation={a:s["confirmation"] for a,s in scores.items()},joint_minus_additive=delta,parity=parity))
    text=["# Training a transformer to predict the opposing pair","",
        "Both heads use the active allies, public targets, move embeddings and global token from the same frozen battle transformer. The shared action network scores each option. The joint head also learns how the two selected commands interact. Both train on the same stratified bootstrap of matchups with the same optimization schedule and opponent weights.",
        "","| Predicted reply | Held-out joint log loss | Exact-pair prediction | Full-game score | Change from mechanics predictor, points [95%] |",
        "|---|---:|---:|---:|---:|"]
    def row(name,metric,s,change):
        text.append(f"| {name} | {np.mean([m['weighted_nll'] for m in metric]):.4f} | {report.percent(np.mean([m['weighted_top1'] for m in metric]))} | {report.percent(s['weighted_score'])} | {change} |")
    row("BC logits and public move mechanics",before,parent,"Reference")
    for a,name in (("tokenunary","Contextual per-ally scores"),("tokenjoint","Contextual scores with partner interaction")):
        s=scores[a]["screen"]
        row(name,pred[a],s,report.difference(s["against_mechanics"]))
    text+=["",f"Learning the interaction changed the league score by {report.difference(delta)} points relative to the same shared architecture with separate ally scores. All three policies use the same four seeds and play full native-preview games against five opponents. The interval resamples reciprocal roster matchups.",
        "","| Opponent | Mechanics | Contextual per-ally | With partner interaction |","|---|---:|---:|---:|"]
    for op in data.league.OPPONENTS:
        values=[parent["per_opponent"][op]["score"]]+[scores[a]["screen"]["per_opponent"][op]["score"] for a in train.ARMS]
        text.append(f"| {op} | "+" | ".join(map(report.percent,values))+" |")
    for a,c in scores.items():
        if c["confirmation"]:text+=["",f"{a} scored {report.percent(c['confirmation']['weighted_score'])} on the separate 1,280-game confirmation."]
    if not any(c["confirmation"] for c in scores.values()):text+=["","Neither challenger reached the 70% development threshold."]
    text+=["","[Protocol](protocol.md) · [Verified results](verified.json) · [Exact training and evaluation teams and lineups](../sketch5-mb-contextual-reply-learning/team-matrices.json)"]
    (tokens.OUT/"README.md").write_text("\n".join(text)+"\n")
    print("\n".join(text),flush=True)


if __name__=="__main__":main()

