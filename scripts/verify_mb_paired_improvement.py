"""Verify the paired-command training arms, their held-out decisions and any promoted league scores."""
import json
from pathlib import Path
import numpy as np

import mb_paired_improvement_bank as b
import train_mb_paired_improvement as fit
from eval_mb_seventy import OUT as score_dir


def read(p):return json.loads(p.read_text())


def main():
    status={}
    for name in ("data","fit","fit-additive","eval","eval-additive","diagnose"):
        status[name]=int((b.RUN/f"{name}.status").read_text().strip())
    assert set(status.values())=={0}
    gate=read(b.OUT/"pilot-decision.json")
    assert gate["advance"]
    matrix=read(b.OUT/"data.json")
    assert len(matrix["fixtures"])==144
    split={v:[r for r in matrix["fixtures"] if r["validation"]==v] for v in (True,False)}
    def roster(rr):return {r[k] for r in rr for k in ("own","foe")}
    assert (len(split[False]),len(split[True]))==(96,48)
    assert not roster(split[False]).intersection(roster(split[True]))
    pilot={g["index"] for g in read(b.audit.OUT/"transfer.json")["records"]}
    assert not pilot.intersection(r["index"] for r in matrix["fixtures"])
    full_games=0
    for row in matrix["fixtures"]:
        g=read(b.RUN/"branches"/f"{row['index']}-{row['root']}.json")
        assert all(g[k]==row[k] for k in ("sim","own","foe","seed")) and g["opponent"]==row["op"]
        outcomes=np.array(g["deployed"])
        assert outcomes.shape==(4,4) and np.isin(outcomes,[0,.5,1]).all()
        full_games+=outcomes.size
    assert full_games==2304
    hashes={}
    validation=[(r["sim"],r["own"],r["foe"],r["op"]) for r in split[True]]
    for arm in (*fit.ARMS,"pairedadditive"):
        for seed in fit.SEEDS:
            r=read(b.OUT/f"{arm}-{seed}.json")
            assert len(r["epochs"])==8 and np.isfinite(r["epochs"]).all()
            assert [(v["sim"],v["own"],v["foe"],v["op"]) for v in r["validation"]]==validation
            ck=fit.checkpoint(seed,arm)
            hashes[str(ck.relative_to(b.league.ROOT))]=b.league.v1.filehash(ck)
    main_gate=read(b.OUT/"screen-decision.json")["advance"]
    companion=read(b.OUT/"additive-decision.json")["advance"]
    promoted=set(fit.ARMS if main_gate else ())|set(("pairedadditive","paireddeployed") if companion else ())
    screens={}
    for arm in sorted(promoted):
        score=read(score_dir/f"{arm}-screen.json")
        assert score["actor"]["games"]==score["heuristic"]["games"]==640
        screens[arm]={m:score[m]["weighted_score"] for m in ("actor","heuristic")}
    b.league.v1.save(b.OUT/"verified.json",dict(stages=status,branch_full_games=full_games,
        fit_boards=96,validation_boards=48,fit_rosters=len(roster(split[False])),validation_rosters=len(roster(split[True])),
        checkpoints=hashes,screened=screens))
    print("Verified",len(hashes),"checkpoints,",full_games,"terminal games, screens",screens,flush=True)


if __name__=="__main__":
    main()

