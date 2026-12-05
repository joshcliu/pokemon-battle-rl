"""Trace a deployed terminal actor on held trajectories and mark extrapolation beyond the measured pair."""
from pathlib import Path
import numpy as np
import torch

import train_mb_reply_conditioned_actor as train

study,data,league=train.study,train.data,train.league


def dest(g):
    return study.RUN/"coverage"/f"{g['index']}-{g['rep']}.json"


@torch.no_grad()
def trace(g):
    if dest(g).exists():return
    archived=data.load_gzip(data.filename(g,g["rep"]))
    labelled=data.load_gzip(study.labels.path(g,g["rep"]))
    assert archived["sim"]==labelled["sim"]
    entries={r["request"]:r for r in labelled["rows"]}
    old=data.context.policy(g["seed"],g["own"],g["foe"],"heuristic")
    m=data.Match();league.league_opponent(m,g["op"],g["own"],g["foe"])
    m.reset(g["own"],g["foe"],g["sim"],g["seat"],preview="native")
    torch.manual_seed(g["sim"]+700000000)
    model=train.model(g["seed"]);out=[]
    for request in range(600):
        raw=data.batch_obs(m.obs())
        i=entries.get(request)
        if i is not None:
            assert "base" in i and i["turn"]==m.battle.turn
            orders=[league.text_choice(m.view,a).removeprefix("/choose ") for a in i["actions"]]
            x=train.design(np.asarray(i["features"],float),orders)
            k=train.pick(np.asarray(i["base"],float),x,model["coef"],model["strength"])
            base=i["baseline"];teacher=i["informed"]
            informed=np.asarray(i["teacher"])
            out.append(dict(request=request,turn=i["turn"],base=base,teacher=teacher,picked=k,
                       changed=k!=base,marked=teacher!=base,aligned=k!=base and k==teacher,
                       third=k not in (base,teacher),forecast_gain=float(informed[k]-informed[base])))
        done,reward=m.step(old(m,m.view,raw))
        if done:break
    assert done and len(out)==len(entries)
    assert (reward,m.lineup,m.opponent.lineup,m.battle.turn)==(archived["reward"],g["lineup"],g["opp_lineup"],archived["turns"])
    league.write_locked(dest(g),dict(index=g["index"],rep=g["rep"],op=g["op"],rows=out))


def main():
    data.init()
    games=[r for r in data.read(study.labels.OUT/"labels.json") if r["validation"]]
    study.exp.pool(trace,[r for r in games if not dest(r).exists()],32)
    rows=[dict(index=g["index"],rep=g["rep"],op=g["op"],**r) for g in games for r in data.read(dest(g))["rows"]]
    assert len(rows)==996
    changed=[r for r in rows if r["changed"]]
    strata=[("Teacher agreed with original",lambda r:not r["marked"]),("Teacher preferred an alternative",lambda r:r["marked"])]
    md=["# Where the allied chooser changed play","",
        "The terminal-trained actor learned from positions where an informed search disagreed with its public counterpart. Only those two moves received paired terminal labels at each fitting position. Deployment allowed the correction to choose among all eight candidates. This audit replays the 996 held-out decisions with frozen public forecasts and assigns the checkpoint belonging to each matchup.","",
        "| Held-out turns | Turns | Actor changed | Chose the informed alternative | Chose a move outside the original and informed choices |","|---|---:|---:|---:|---:|"]
    for title,test in strata:
        sub=[r for r in rows if test(r)]
        md.append(f"| {title} | {len(sub)} | {sum(r['changed'] for r in sub)} | {sum(r['aligned'] for r in sub)} | {sum(r['third'] for r in sub)} |")
    md+=["",f"The actor changed {len(changed)}/{len(rows)} decisions. Of its changes, {sum(r['third'] for r in changed)}/{len(changed)} fell outside the two choices compared by the training procedure. The prefix, native fours, historical result and turn count were verified for all {len(games)} complete replays. These decisions came from the archived trajectories. Full games measure performance after the challenger’s own deviations.","",
       "[All audited actions](action-coverage.json) · [Full-game outcomes](README.md) · [Terminal repeatability](return-reliability.md)"]
    league.write_locked(study.OUT/"action-coverage.json",dict(games=len(games),rows=rows))
    (study.OUT/"action-coverage.md").write_text("\n".join(md)+"\n")
    print(md[7:],flush=True)


if __name__=="__main__":main()

