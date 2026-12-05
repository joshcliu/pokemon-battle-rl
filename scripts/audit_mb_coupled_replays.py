"""Isolate the first physical override with matched native replay interventions."""
from pathlib import Path
from unittest.mock import patch

import audit_mb_fallen_allies as replay
import eval_mb_coupled_shortlist_choice as heads

data,league,OUT,RUN=heads.data,heads.league,heads.OUT,heads.RUN


def path(r):return RUN/"first-override"/f"{r['index']}-{r['direction']}.json"


def replay_changed(r):
    result=path(r)
    if result.exists():return
    with patch.object(replay,"study",heads):
        original,old_digest,a=replay.run(r,heads.study.SHORT)
        learned,new_digest,b=replay.run(r,heads.study.SEPARATE)
        assert [original,learned]==r["scores"][1:3] and [old_digest,new_digest]==r["digests"][1:3]
        left,right=next((left,right) for left,right in zip(a,b) if left["action"]!=right["action"])
        assert left["digest"]==right["digest"] and left["step"]==right["step"]
        once,_,_=replay.run(r,heads.study.SHORT,right)
    league.write_locked(result,dict(index=r["index"],direction=r["direction"],op=r["op"],seed=r["seed"],sim=r["sim"],
                       own=Path(r["own"]).stem,foe=Path(r["foe"]).stem,lineup=r["lineup"],opp_lineup=r["opp_lineup"],
                       before=left,after=right,result=[original,once,learned]))


def main():
    rows=data.read(OUT/"selection.json")["fixtures"]
    changed=[r for r in rows if r["scores"][1]!=r["scores"][2]]
    heads.s.old.exp.pool(replay_changed,[r for r in changed if not path(r).exists()],18)
    cases=[data.read(path(r)) for r in changed]
    text=["# What happens when the chooser overrides search?","",
          "Both players used the identical separately trained proposer. For every fixture on which changing the chooser changed the outcome, the simulator reproduced both complete original transcripts. A third replay used just the first learned override and then handed every subsequent decision to the search player. These are interventions on the recorded random seeds.","",
          "| Change when learned chooser plays all turns | Fixtures | First override alone reproduced the final result |",
          "|---|---:|---:|"]
    groups={}
    for sign,key in ((-1,"worsened"),(1,"improved")):
        group=[r for r in cases if (r["result"][2]-r["result"][0])*sign>0]
        groups[key]=dict(games=len(group),first_reproduced=sum(r["result"][1]==r["result"][2] for r in group))
        text.append(f"| {key.capitalize()} | {len(group)} | {groups[key]['first_reproduced']} |")
    text+=["","The examples are the first fixture in each direction where a single change alone reproduced the final result, if available.","",
           "| Our six / their six | Opponent, turn | Search order | Learned order | Search / first change only / full chooser |",
           "|---|---|---|---|---:|"]
    for sign in (-1,1):
        r=next((r for r in cases if (r["result"][2]-r["result"][0])*sign>0 and r["result"][1]==r["result"][2]),None)
        if r:
            res=" / ".join(str(int(x)) if x in (0,1) else str(x) for x in r["result"])
            text.append(f"| {r['own']} / {r['foe']} | {r['op']}, turn {r['before']['turn']} | {r['before']['order']} | {r['after']['order']} | {res} |")
    text+=["","[Every replay intervention and original lineups](first-override.json) · [Exact team matrix](team-matrix.md)"]
    league.write_locked(OUT/"first-override.json",dict(groups=groups,cases=cases))
    (OUT/"first-override.md").write_text("\n".join(text)+"\n");print("\n".join(text),flush=True)


if __name__=="__main__":
    data.init();main()

