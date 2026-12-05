"""Verify that the nested coverage models differ in fitting boards at equal optimizer compute."""
import json
import numpy as np
import mb_command_coverage as bank
import train_mb_command_coverage as training
from eval_mb_seventy import OUT as scores


def read(path):return json.loads(path.read_text())


def main():
    stages={k:int((bank.RUN/f"{k}.status").read_text()) for k in ("collect","train","score","summarize")}
    assert set(stages.values())=={0}
    spec=read(bank.OUT/"inputs.json");data=read(bank.OUT/"data.json");result=read(bank.OUT/"decision.json")
    rr=data["matrix"]
    small=set(map(tuple,spec["small"]));large=set(map(tuple,spec["large"]));val=set(map(tuple,spec["validation"]))
    assert small<large and large.isdisjoint(val) and (len(small),len(large),len(val))==(96,288,40)
    prior=read(bank.original.OUT/"data.json")["fixtures"]+read(bank.original.audit.OUT/"transfer.json")["records"]
    pair=lambda r:tuple(sorted((r["own"],r["foe"])))
    assert len({pair(r) for r in rr})==328 and {pair(r) for r in rr}.isdisjoint(pair(r) for r in prior)
    teams={g:{t for r in rr if r["validation"]==g for t in pair(r)} for g in (True,False)}
    assert teams[True].isdisjoint(teams[False])
    counts={}
    for key,subset,expected in (("small",small,bank.SMALL),("large",large,bank.LARGE),("validation",val,bank.VAL)):
        counts[key]=[sum(tuple(r["spec"]) in subset and r["op"]==op for r in rr) for op in bank.original.league.OPPONENTS]
        assert counts[key]==expected
    hashes={};all_games=0
    for r in rr:
        i,j=r["spec"]
        games=read(bank.RUN/"branches"/f"{i}-{j}.json")
        assert games["sim"]==r["sim"] and (games["own"],games["foe"])==(r["own"],r["foe"])
        y=np.array(games["deployed"])
        assert y.shape==(4,4) and np.isin(y,[0,.5,1]).all()
        all_games+=y.size
    assert all_games==5248
    schedule=[(r["sim"],r["own"],r["foe"],r["op"]) for r in rr if r["validation"]]
    for arm in training.ARMS:
        for seed in training.common.SEEDS:
            tr=read(bank.OUT/f"{arm}-{seed}.json")
            assert tr["steps"]==192 and len(tr["fit"])==int(arm.removeprefix("coverage"))
            assert schedule==[(r["sim"],r["own"],r["foe"],r["op"]) for r in tr["validation"]]
            p=training.checkpoint(seed,arm)
            hashes[str(p.relative_to(bank.original.league.ROOT))]=bank.original.league.v1.filehash(p)
        if result["advance"]:
            score=read(scores/f"{arm}-screen.json")
            assert score["actor"]["games"]==score["heuristic"]["games"]==640
    bank.original.league.v1.save(bank.OUT/"verified.json",dict(stages=stages,terminal_games=all_games,
        count_by_opponent=counts,fitting_rosters=len(teams[False]),validation_rosters=len(teams[True]),
        checkpoint_hashes=hashes,updates_per_model=192,league_screened=result["advance"]))
    print("Verified",all_games,"terminal games and",len(hashes),"matched checkpoints",flush=True)


if __name__=="__main__":main()

