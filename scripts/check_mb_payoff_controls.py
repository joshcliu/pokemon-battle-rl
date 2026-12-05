"""Zero each treatment and compare complete transcripts on the newly locked fixtures."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
import mb_payoff_and_replacement as study

data,league=study.data,study.league


@torch.no_grad()
def game(t):
    r,name=t;dest=study.RUN/"identity"/f"{r['index']}-{r['direction']}-{name}.json"
    if dest.exists():return
    own,foe,s=r["own"],r["foe"],r["seed"]
    audit=[dict(eligible=0,changed=0),dict(eligible=0,changed=0)]
    with patch.object(study.moves,"model",lambda *_:{}),patch.object(study.reserves,"model",lambda *_:{}),patch.object(study.moves,"pick",lambda *_:0),patch.object(study.reserves,"choose",lambda *_:0):
        act=study.policy(name,s,own,foe,audit);m=data.Match()
        league.league_opponent(m,r["op"],own,foe);m.reset(own,foe,r["sim"],r["seat"],preview="native")
        torch.manual_seed(r["sim"]+700000000)
        while True:
            done,reward=m.step(act(m,m.view,data.batch_obs(m.obs())))
            if done:break
    rows=m.battle.input_log[2:]
    digest=hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    league.write_locked(dest,dict(**r,mode=name,simulator_requests=len(rows),turns=m.battle.turn,
                                digest=digest,reward=reward,lineup=m.lineup,opp_lineup=m.opponent.lineup,audit=audit))


def main():
    matrix=data.read(study.OUT/"inputs.json")["matrix"]
    selected=[]
    for i,op in enumerate(league.OPPONENTS):
        for d in (0,1):
            rs=[r for r in matrix if r["op"]==op and r["direction"]==d and r["seed"]==data.SEEDS[(i+d)%4]]
            selected.append(rs[0])
    tasks=[(r,k) for r in selected for k in ("incumbent","both")]
    study.study.pool(game,tasks,6)
    rows=[]
    for r in selected:
        a,b=[data.read(study.RUN/"identity"/f"{r['index']}-{r['direction']}-{k}.json") for k in ("incumbent","both")]
        assert all(a[k]==b[k] for k in ("digest","simulator_requests","reward","turns","lineup","opp_lineup"))
        assert all(c["changed"]==0 for c in b["audit"]);rows.append(b)
    league.write_locked(study.OUT/"identity.json",dict(games=rows,requests=sum(r["simulator_requests"] for r in rows),source=league.v1.filehash(Path(__file__))))
    print("matched",len(rows),"complete transcripts",sum(r["simulator_requests"] for r in rows),"requests",flush=True)


if __name__=="__main__":main()

