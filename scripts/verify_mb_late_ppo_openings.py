"""Verify unchanged native opening transcripts for both late-game joint PPO policies."""
import hashlib
import json

import torch
import mb_late_joint_ppo as exp

data,league,OUT=exp.data,exp.league,exp.OUT


def opening(row,arm):
    m=data.Match(independent=True)
    try:
        league.league_opponent(m,row["op"],row["own"],row["foe"])
        play=exp.policy(row["seed"],arm,row["own"],row["foe"],{})
        m.reset(row["own"],row["foe"],row["sim"],row["seat"],preview="native")
        torch.manual_seed(row["sim"]+700000000)
        done=False;y=0;decisions=0
        while not done and m.view.turn<=2:
            obs=data.batch_obs(m.obs());done,y=m.step(play(m,m.view,obs));decisions+=1
        h=hashlib.sha256(json.dumps(m.battle.input_log[2:],sort_keys=True,separators=(",",":")).encode()).hexdigest()
        return dict(lineup=m.lineup,opp_lineup=m.opponent.lineup,requests=decisions,digest=h,terminal=done,reward=y)
    finally:m.battle.close()


def check(row):
    original=opening(row,exp.BASE)
    assert original["requests"]>0
    assert original==opening(row,exp.LATE)==opening(row,exp.TRAINED)
    league.write_locked(exp.RUN/"openings"/(str(row["index"])+"-"+str(row["direction"])+".json"),dict(**row,**original))


def main():
    matrix=data.read(OUT/"inputs.json")["matrix"]
    rows=[next(r for r in matrix if r["seed"]==k and r["op"]==op) for k in data.SEEDS for op in league.OPPONENTS]
    exp.s.old.exp.pool(check,rows,8)
    results=[data.read(exp.RUN/"openings"/(str(r["index"])+"-"+str(r["direction"])+".json")) for r in rows]
    league.write_locked(OUT/"opening-parity.json",results)
    print(len(results),"three-way opening transcripts matched",flush=True)


if __name__=="__main__":data.init();main()

