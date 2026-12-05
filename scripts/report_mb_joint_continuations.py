"""Report whether predictions for the later simulated opponent moves transfer to real wins."""
import eval_mb_joint_continuations as run
import report_mb_contextual_replies as fmt


def main():
    p=run.data.read(run.OUT/"prediction.json");s=run.data.read(run.OUT/"selection.json");v=run.data.read(run.OUT/"verified.json")
    assert all(int((run.RUN/(k+".status")).read_text())==0 for k in ("fit","parity","select","screen"))
    assert s["selected"]==v["selected"]
    a,b=p["results"]["original"],p["results"]["learned"]
    md=["# Learn the opposing pair in turns two and three of search","",
        f"On held-out observed moves, the later-turn policy improved joint log loss from {a['weighted_nll']:.3f} to {b['weighted_nll']:.3f}. Its most probable legal pair matched {fmt.percent(b['weighted_top1'])} of observed orders, compared with {fmt.percent(a['weighted_top1'])} for the heuristic. These predictions use only simulator mechanics available after a hypothetical turn.",
        "","The deployed reference uses the modal learned opponent reply at the root. In the following two simulated turns, each arm changes only the opponent policy or its sampling. Every policy retains eight candidate joint commands, eight worlds, and the same learned battle actor and leaf value."]
    names={"heuristicsample":"Heuristic, sampled","heuristicmodal":"Heuristic, modal","learnedlatersample":"Learned, sampled","learnedlatermodal":"Learned, modal"}
    if "scores" in s:
        md+=["","| Later opposing move policy | Weighted validation score | Change from sampled heuristic, points [paired 95%] |","|---|---:|---:|"]
        for arm,key in zip(run.ARMS,(None,"mode_only","learned_only","both"),strict=True):
            if key is None:delta="Reference"
            else:
                c=s["contrasts"][key];lo,hi=c["interval"];delta=f"{fmt.points(c['delta'])} [{fmt.points(lo)}, {fmt.points(hi)}]"
            md.append(f"| {names[arm]} | {fmt.percent(s['scores'][arm])} | {delta} |")
        c=s["contrasts"]["interaction"];lo,hi=c["interval"]
        md+=["",f"The model-by-sampling interaction was {fmt.points(c['delta'])} points [{fmt.points(lo)}, {fmt.points(hi)}]. Each cell used the same 128 full games on 64 roster-disjoint matchups."]
    if v["screen"]:
        r=v["screen"];assert r["games"]==640
        md+=["",f"{names[v['selected']]} qualified and scored **{fmt.percent(r['weighted_score'])}** on the separate 640-game league. Its paired change from the original modal-root actor was {fmt.difference(r['against_modal'])} points."]
    else:md+=["","No alternative met the threshold for a full league evaluation."]
    if v["confirmation"]:md+=["",f"The independent confirmation scored {fmt.percent(v['confirmation']['weighted_score'])}."]
    md+=["","[Protocol](protocol.md) · [All validation pairings, seeds and fours](selection.json) · [Verified league result](verified.json) · [Exact 640-game league matrix](../sketch5-mb-contextual-reply-learning/team-matrices.json)"]
    (run.OUT/"README.md").write_text("\n".join(md)+"\n");print("\n".join(md),flush=True)


if __name__=="__main__":main()

