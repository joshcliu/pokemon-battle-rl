"""Trace the first physical move changed by staged joint training on matched full games."""
from pathlib import Path
from unittest.mock import patch

import audit_mb_fallen_allies as replay
import eval_mb_staged_joint_credit as ev

data,league,OUT=ev.data,ev.league,ev.OUT


def run():
    result=data.read(OUT/"selection.json")
    rows=result["fixtures"]
    changed=[r for r in rows if r["digests"][1]!=r["digests"][4]]
    tally={"changed_transcripts":len(changed),"improved":sum(r["scores"][4]>r["scores"][1] for r in rows),
           "worsened":sum(r["scores"][4]<r["scores"][1] for r in rows),"total":len(rows)}
    cases=[]
    with patch.object(replay,"study",ev.train):
        for sign in (1,-1):
            r=next((r for r in rows if sign*(r["scores"][4]-r["scores"][1])>0),None)
            if not r:continue
            a,ha,t0=replay.run(r,ev.ARMS[1]);b,hb,t1=replay.run(r,ev.ARMS[4])
            assert (a,b,ha,hb)==(r["scores"][1],r["scores"][4],r["digests"][1],r["digests"][4])
            before,after=next((x,y) for x,y in zip(t0,t1) if x["action"]!=y["action"])
            assert before["digest"]==after["digest"] and before["step"]==after["step"]
            one,_,_=replay.run(r,ev.ARMS[1],after)
            cases.append(dict(fixture={k:r[k] for k in ("own","foe","op","seed","lineup","opp_lineup","seat","sim","index","direction")},
                    independent=before,coupled=after,scores=[a,one,b],transcripts=[ha,hb]))
    league.write_locked(OUT/"first-changes.json",dict(**tally,examples=cases))
    md=["# Which battle orders actually changed?","",
        f"Independent and fully coupled training produced different transcripts on {len(changed)} of {len(rows)} matched full games. Coupling improved {tally['improved']} results and worsened {tally['worsened']}. The remaining matches finished with the same score.","",
        "The examples use the first fixture in each direction. Both complete trajectories reproduced their original hashes. The middle score switches the first differing joint order, then gives control back to the independent policy for the rest of that seed.","",
        "| Our team / their team | Opponent | Turn | Our active pair | Their active pair | Independent order | Coupled order | Independent / first order changed / coupled |",
        "|---|---|---:|---|---|---|---|---|"]
    for case in cases:
        r=case["fixture"];a=case["independent"];b=case["coupled"];active=[str(v or 'empty') for v in a["active"]]
        md.append(f"| {Path(r['own']).stem} / {Path(r['foe']).stem} | {r['op']} | {a['turn']} | {', '.join(active[:2])} | {', '.join(active[2:])} | {a['order']} | {b['order']} | {' / '.join(f'{x:g}' for x in case['scores'])} |")
    md+=["","[Native submitted fours, observations and full-game replay hashes](first-changes.json) · [Paired experiment](README.md)"]
    (OUT/"first-changes.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":
    data.init();run()

