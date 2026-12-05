"""Evaluate both PPO critics on identical full-game board states, clustered by matchup."""
import argparse
import hashlib
import json

import numpy as np
import torch

import eval_mb_onpolicy_final_critic as experiment

study,data,league=experiment.study,experiment.data,experiment.league
OUT,RUN=study.OUT,study.RUN


def path(r):
    return RUN/"calibration"/f"{r['index']}-{r['direction']}.pkl.gz"


def replay(r):
    dest=path(r)
    if dest.exists():return
    frames=[]
    choose=study.policy(r["seed"],study.ARMS[0],0,r["own"],r["foe"],{},records=frames)
    m=data.Match()
    league.league_opponent(m,r["op"],r["own"],r["foe"])
    m.reset(r["own"],r["foe"],r["sim"],r["seat"],preview="native")
    torch.manual_seed(r["sim"]+700000000)
    while True:
        done,reward=m.step(choose(m,m.view,data.batch_obs(m.obs())))
        if done:break
    h=hashlib.sha256(json.dumps(m.battle.input_log[2:],sort_keys=True,separators=(",",":")).encode()).hexdigest()
    ref=data.read(experiment.path(r,study.BASE))
    assert h==ref["digest"] and (1+reward)/2==ref["score"]
    data.save_gzip(dest,dict(**r,digest=h,outcome=ref["score"],frames=[v["example"] for v in frames]))


@torch.no_grad()
def score():
    matrix=data.read(OUT/"inputs.json")["matrix"]
    games=[]
    names=("Initial search probability","Detached critic","Shared critic")
    for r in matrix:
        x=data.load_gzip(path(r))
        frames=x["frames"]
        ps=[]
        for arm,u in ((study.ARMS[0],0),(study.ARMS[0],study.UPDATES),(study.ARMS[1],study.UPDATES)):
            net=study.frozen(r["seed"],arm,u)
            ps.append(np.concatenate([net(frames[i:i+32],arm==study.ARMS[1])[1].numpy()
                      for i in range(0,len(frames),32)]).tolist() if frames else [])
        games.append(dict(**r,score=x["outcome"],pred=ps,digest=x["digest"]))
    weights=data.read(league.OUT/"weights.json")["weights"]
    summary={}
    md=["# Do the two trained critics predict held-out game outcomes?","",
        "Both critics and the initial search estimate score the same boards from the fixed slot-averaged player's held-out trajectories. Each game first averages its decision errors so long games do not get extra weight. The value target is the terminal outcome under that fixed continuation. A critic trained under its own stochastic policy may face a different continuation at deployment.","",
        "| Held-out trajectory | Games with a prediction | Search Brier | Detached Brier | Shared Brier | Shared minus detached [paired 95%] |","|---|---:|---:|---:|---:|---:|"]
    for kind in ("all","opening","last"):
        rng=np.random.default_rng(982145)
        pt=np.zeros(3);boot=np.zeros((24000,3));n=0
        for op,w in weights.items():
            groups={}
            for g in games:
                if g["op"]!=op or not len(g["pred"][0]):continue
                err=(np.array(g["pred"])-g["score"])**2
                err=err.mean(1) if kind=="all" else err[:,0 if kind=="opening" else -1]
                groups.setdefault(g["index"],[]).append(err)
                n+=1
            arr=np.stack([np.mean(v,axis=0) for v in groups.values()])
            pt+=w*arr.mean(0)
            boot+=w*arr[rng.integers(len(arr),size=(len(boot),len(arr)))].mean(1)
        lo,hi=np.quantile(boot[:,2]-boot[:,1],[.025,.975])
        summary[kind]=dict(games=n,means=dict(zip(names,pt.tolist(),strict=True)),delta=pt[2]-pt[1],interval=[lo,hi])
        md.append(f"| {kind.capitalize()} | {n} | {pt[0]:.4f} | {pt[1]:.4f} | {pt[2]:.4f} | {pt[2]-pt[1]:+.4f} [{lo:+.4f}, {hi:+.4f}] |")
    md+=["",f"All {len(games)} full-game transcripts matched the baseline. The audit covers {sum(len(r['pred'][0]) for r in games)} searchable decisions. Opening and last refer to the first and last decisions with three eligible commands. Lower Brier scores indicate more accurate win probabilities. The interval resamples reciprocal roster pairs within each opponent.","",
        "[Every prediction, outcome, fixture and digest](critic-calibration.json) · [PPO training and full-game results](README.md)"]
    league.write_locked(OUT/"critic-calibration.json",dict(summary=summary,games=games))
    (OUT/"critic-calibration.md").write_text("\n".join(md)+"\n")
    print("\n".join(md[4:10]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("replay","score"))
    p.add_argument("--jobs",type=int,default=32)
    a=p.parse_args()
    data.init()
    if a.stage=="score":score()
    else:
        rows=data.read(OUT/"inputs.json")["matrix"]
        study.s.old.exp.pool(replay,[r for r in rows if not path(r).exists()],a.jobs)

