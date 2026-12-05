"""Reproduce the archived validation trajectories and compare proposal coverage."""
import multiprocessing
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import mb_partner_proposals as test

data,league=test.data,test.league


@torch.no_grad()
def baseline(task):
    fixture,rep=task
    control=data.read(test.incumbent.trial_path("modalreply",fixture,rep))
    dest=test.RUN/"audit"/f"{fixture['index']}-{rep}.json"
    if dest.exists():return
    own,foe,op,seed,sim,seat=(control[k] for k in ("own","foe","op","seed","sim","seat"))
    m=data.Match();actor=test.incumbent.policy(seed,own,foe,"modalreply")
    league.league_opponent(m,op,own,foe);m.reset(own,foe,sim,seat,preview="native")
    assert [m.lineup,m.opponent.lineup]==[control["lineup"],control["opp_lineup"]]
    torch.manual_seed(sim+700000000)
    counts=dict(searched=0,eligible=0)
    def capture(*args):
        r=data.ORIGINAL_PLANNER(*args)
        if r["ids"] is not None:
            acts=r["pairs"][r["ids"]].tolist()
            counts["searched"]+=1
            counts["eligible"]+=int(bool(test.crossed.alternatives(acts,r["values"]+r["gap"],acts.index(r["action"]))))
        return r
    while True:
        with patch.object(league,"plan",capture):
            action=actor(m,m.view,data.batch_obs(m.obs()))
        done,reward=m.step(action)
        if done:break
    assert reward==control["reward"] and m.battle.turn==control["turns"]
    league.v1.save(dest,dict(index=fixture["index"],rep=rep,sim=sim,**counts))


def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument("--jobs",type=int,default=12);args=ap.parse_args()
    rows=[r for r in data.fixture_bank() if r["validation"]]
    tasks=[(r,j) for r in rows for j in (0,1)]
    with ProcessPoolExecutor(args.jobs,mp_context=multiprocessing.get_context("spawn"),initializer=data.init) as pool:
        futures=[pool.submit(baseline,t) for t in tasks]
        for n,f in enumerate(as_completed(futures),1):
            f.result()
            if n%32==0:print(n,"/",len(futures),flush=True)
    archived=[data.read(test.RUN/"audit"/f"{r['index']}-{j}.json") for r,j in tasks]
    selection=data.read(test.OUT/"selection.json");r=data.read(test.OUT/"verified.json")
    control={k:sum(row[k] for row in archived) for k in ("eligible","searched")}
    audit=selection["audit"]
    league.write_locked(test.OUT/"coverage.json",dict(baseline=control,challenger=audit,
        fixtures=archived,code=league.v1.filehash(Path(__file__))))
    lo,hi=selection["interval"]
    md=["# Testing partner combinations before search","",
        f"Across 128 matched full games on training-validation rosters, the original proposal rule scored {100*selection['control']:.2f}% and the partner-completion rule scored {100*selection['candidate']:.2f}%. The weighted change was {100*selection['delta']:+.2f} points [paired 95% interval {100*lo:+.2f}, {100*hi:+.2f}].",
        "",f"Keeping the first six proposals and allowing up to two different combinations changed the shortlist on {audit['changed_slots']}/{audit['searched']} searched turns. Search chose an introduced move {audit['new_chosen']} times. The winner belonged to a complete two-by-two comparison on {control['eligible']}/{control['searched']} original turns ({100*control['eligible']/control['searched']:.1f}%) and {audit['eligible']}/{audit['searched']} challenger turns ({100*audit['eligible']/audit['searched']:.1f}%). These are turns on the two policies’ respective trajectories. All 128 original outcomes, game lengths and native fours were reproduced.",
        "","Both players used native BC preview. Each policy used the identical 64 roster matchups with two battle seeds apiece, all five opponents, and checkpoint seeds 2–5. Each turn allowed eight joint commands, eight hypothetical worlds and three simulated turns."]
    if r["screen"]:
        md.extend(["",f"The separate 640-game frozen league score was **{100*r['screen']['weighted_score']:.2f}%**."])
        if r["confirmation"]:md.append(f"Independent 1,280-game confirmation scored {100*r['confirmation']['weighted_score']:.2f}%.")
    else:md.extend(["","The change fell below the one-point entry criterion for the 640-game league."])
    md+=["","[Protocol](protocol.md) · [Exact rosters, seeds, native fours and outcomes](selection.json) · [Verified control replays](coverage.json) · [League entry and result](verified.json)"]
    (test.OUT/"README.md").write_text("\n".join(md)+"\n")
    print("\n".join(md),flush=True)


if __name__=="__main__":main()

