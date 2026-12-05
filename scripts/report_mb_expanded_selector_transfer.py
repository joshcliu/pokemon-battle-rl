"""Evaluate the fitted public chooser against independent continuations on the menu pilot."""
from pathlib import Path
import numpy as np

import mb_expanded_joint_selector as model
import mb_joint_continuation_credit as continuation
from mb_joint_selector_menu import display

pilot,p,data,league,s = model.pilot,model.p,model.data,model.league,model.s
OUT,RUN=model.OUT,model.RUN


def root(row):
    i,k=row["index"],row["seed"]
    old=data.read(pilot.rootfile(i))
    board=pilot.original(i)
    m=data.Match(independent=True)
    try:
        league.league_opponent(m,row["op"],row["own"],row["foe"])
        m.reset(row["own"],row["foe"],row["sim"],row["seat"],preview="native")
        for step in board["prefix"]:
            m.battle.step(step["choices"])
        assert data.old.digest(m.obs())==old["digest"] and (m.lineup,m.opponent.lineup)==(row["lineup"],row["opp_lineup"])
        player=p.previous.Player(k,row["own"],row["foe"],p.BASE,{})
        _,packet=model.observe(player,m,m.view,data.batch_obs(m.obs()),old["shortlist"])
        a=old["actions"]
        assert packet["actions"]==[a[0][0],a[0][1],a[1][1],a[2][1]]
        values={}
        for source in (model.JOINT,model.SEP):
            params=np.asarray(data.read(model.modelpath(source))["chooser"],np.float32)
            z=packet["features"]@params
            valid=packet["prior"]>0
            adjusted=np.full(4,-np.inf);adjusted[valid]=z[valid]+np.log(packet["prior"][valid])
            ordinary=int(adjusted.argmax());neutral=int(np.where(valid,z,-np.inf).argmax())
            values[source]=dict(choice=ordinary,unanchored=neutral,gap=float((z[valid]-z[0]).max()),
                                changed=packet["actions"][ordinary]!=packet["actions"][0])
        gain=[]
        for f in (pilot.drawpath,continuation.path):
            q=continuation.scores([data.read(f(i,d)) for d in pilot.DRAWS]).mean(0)
            choices=[values[model.SEP]["choice"],values[model.JOINT]["choice"],values[model.JOINT]["unanchored"]]
            gain.append((q[choices]-q[0]).tolist())
        league.write_locked(RUN/"transfer"/f"{i}.json",dict(index=i,seed=k,op=row["op"],own=row["own"],foe=row["foe"],
            lineup=m.lineup,opp_lineup=m.opponent.lineup,actions=packet["actions"],policies=values,gain=gain))
    finally:
        m.battle.close()


def main():
    assert (RUN/"fit.status").read_text().strip()=="0"
    assert (continuation.RUN/"report.status").read_text().strip()=="0"
    rows=data.read(pilot.OUT/"inputs.json")["fixtures"]
    training=data.read(OUT/"inputs.json")["training"]
    used={tuple(sorted((r["own"],r["foe"]))) for r in training}
    assert all(tuple(sorted((r["own"],r["foe"]))) not in used for r in rows)
    s.old.exp.pool(root,[r for r in rows if not (RUN/"transfer"/f"{r['index']}.json").exists()],18)
    records=[data.read(RUN/"transfer"/f"{r['index']}.json") for r in rows]
    rng=np.random.default_rng(747768)
    means=np.zeros((2,3))
    boot=np.zeros((16000,2,3))
    for op,w in data.read(league.OUT/"weights.json")["weights"].items():
        x=np.array([r["gain"] for r in records if r["op"]==op])
        means+=w*x.mean(0)
        boot+=w*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
    effects=[[dict(delta=means[t,j],interval=np.quantile(boot[:,t,j],[.025,.975]).tolist())
              for j in range(3)] for t in (0,1)]
    league.write_locked(OUT/"public-transfer.json",dict(boards=records,effects=effects))
    md=["# Which available gains did the public chooser capture?", "",
        "The 80 held training-roster pairings were excluded from the public head fit. Their earlier terminal-outcome diagnostic motivated expanding the action set. We replayed the same 80 roots with the earlier fixed proposer and eight searched moves, then applied the new public chooser at that one decision. Each chosen move was scored on six matched native endings for each continuation.", "",
        "| Chooser on the same shortlist | Changes from search / 80 | Sampled continuation, gain [95%] | Greedy continuation, gain [95%] |","|---|---:|---:|---:|"]
    for j,(name,arm,choice) in enumerate((("Separate",model.SEP,"choice"),("Joint",model.JOINT,"choice"),
                                         ("Joint, without the search preference",model.JOINT,"unanchored"))):
        changed=sum(r["actions"][r["policies"][arm][choice]]!=r["actions"][0] for r in records)
        md.append(f"| {name} | {changed} | {display(effects[0][j])} pp | {display(effects[1][j])} pp |")
    md+=["","The last row is a decoding diagnostic. The registered players keep their original preference for search and use full games from native preview for model selection.", "",
         "[All 80 turns and predicted moves](public-transfer.json) · [Full-game comparison](README.md)"]
    (OUT/"public-transfer.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":
    data.init()
    main()

