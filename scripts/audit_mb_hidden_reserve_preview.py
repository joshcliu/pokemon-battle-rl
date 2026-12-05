"""Check public lead labels and conditional reserve probabilities against native preview calls."""
import argparse
from collections import Counter
from pathlib import Path
import tempfile

import numpy as np
import torch
from poke_env.environment import DoublesEnv

import mb_hidden_reserve_belief as s


def verify_opening(row):
    public,prior=s.parent.ei.public_info(row["own"],row["foe"],row["seed"])
    m=s.Match(independent=True)
    try:
        s.league.league_opponent(m,row["op"],row["own"],row["foe"])
        m.reset(row["own"],row["foe"],row["sim"],row["seat"],preview="native")
        assert (m.lineup,m.opponent.lineup)==(row["lineup"],row["opp_lineup"])
        leads=s.key(s.belief.index_name(p,prior["profiles"][0]) for p in m.view.opponent_active_pokemon)
        labeled=s.data.read(s.RUN/"labeled"/f"{row['index']}.json")
        theirs=m.battle.players[m.foe]
        actual=s.key(s.belief.index_name(p,prior["profiles"][0]) for p in theirs.active_pokemon)
        selected={s.belief.index_name(p,prior["profiles"][0]) for p in theirs.team.values() if p.selected_in_teampreview}
        illusion=any(s.to_id_str(ability)=="illusion" for _,ability,_,_ in public)
        assert len(selected)==4 and actual==labeled["lead"] and s.key(selected-set(actual.split("|")))==labeled["truth"]
        assert illusion or leads==actual,(row["index"],leads,actual)
        return dict(index=row["index"],validation=row["validation"],public_leads=leads,actual_leads=actual,illusion_sheet=illusion)
    finally:
        m.battle.close()


@torch.no_grad()
def sample_check(row):
    public,prior=s.parent.ei.public_info(row["own"],row["foe"],row["seed"])
    model=s.players()[0]
    ghost=s.Match(independent=True)
    out={}
    try:
        with tempfile.TemporaryDirectory(dir=s.RUN) as td,torch.random.fork_rng(devices=[]):
            file=Path(td)/"public.txt"
            file.write_text(s.synthetic(public,prior["profiles"][0],0))
            lab=s.data.read(s.RUN/"labeled"/f"{row['index']}.json")
            def check(view):
                reference=s.distributions(view)[lab["lead"]]
                total=sum(reference.values())
                q={k:v/total for k,v in reference.items()}
                mons=list(view.team.values())
                ids=[s.to_id_str(m.species) for m in mons]
                lead=set(lab["lead"].split("|"))
                assert lead<=set(ids)
                for j,m in enumerate(mons):m._selected_in_teampreview=ids[j] in lead
                count=Counter()
                torch.manual_seed(620017+row["seed"])
                for _ in range(512):
                    order=model.choose_move(view)
                    a=DoublesEnv.order_to_action(order,view)
                    pair=s.key([ids[int(k)-1] for k in a])
                    assert pair in q
                    count[pair]+=1
                tv=.5*sum(abs(count[k]/512-v) for k,v in q.items())
                assert tv<.12,(row["index"],tv)
                out.update(seed=row["seed"],index=row["index"],distribution=q,native=dict(count),tv=tv)
                for m in mons:m._selected_in_teampreview=False
                return "1234"
            ghost.reset(str(file),row["own"],72658251,"p1",preview_picker=check)
    finally:
        ghost.battle.close()
    return out


if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,default=12)
    args=p.parse_args()
    s.data.init()
    cases=s.data.read(s.parent.OUT/"boards.json")
    with ProcessPoolExecutor(args.jobs,mp_context=get_context("spawn"),initializer=s.data.init) as pool:
        openings=list(pool.map(verify_opening,cases))
        examples=list(pool.map(sample_check,[next(r for r in cases if r["seed"]==k) for k in s.data.SEEDS]))
    s.league.write_locked(s.OUT/"native-audit.json",dict(openings=openings,samples=examples))
    print("public openers verified",len(openings),"native conditional draws",512*len(examples),"TV",[round(r["tv"],4) for r in examples],flush=True)

