"""Verify paired fixtures and summarize the fixed-budget continuation pilot."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAME = "sketch5-mb-neural-continuations"
OUT, RUN = ROOT/"results"/NAME, ROOT/"runs"/NAME

def main():
    files = sorted((RUN/"games").glob("*.json"))
    rows = [json.loads(p.read_text()) for p in files]
    assert len(rows) == 192
    spec = json.loads((OUT/"rosters.json").read_text())
    by = {(r["mode"],r["pair"],r["seed"],r["direction"]):r for r in rows}
    assert len(by) == 192
    modes = ("heuristic","neural","incumbent")
    points = np.empty((3,8,4,2))
    flips = [0,0,0,0]
    equal_opening_actions = 0
    for i,(ap,bp) in enumerate(zip(spec["test_a"],spec["test_b"],strict=True)):
        for j,s in enumerate(range(2,6)):
            for d in (0,1):
                a,b,original = [by[m,i,s,d] for m in modes]
                assert all(a[k]==b[k] for k in ("sim","side","own","foe","lineup","opp_lineup","opening_audit"))
                assert all(a[k]==original[k] for k in ("sim","side","own","foe","lineup","opp_lineup"))
                assert a["opening_audit"]["inputs"]==original["opening_audit"]["inputs"]
                assert a["opening_audit"] and a["opening_audit"]["first_ply"]
                pair = [Path(p).stem for p in (ap,bp)]
                assert [a["own"],a["foe"]] == (pair[::-1] if d else pair)
                for h,r in enumerate((a,b,original)):
                    assert r["reward"] in (-1,0,1)
                    points[h,i,j,d] = (r["reward"]+1)/2
                flips[(2 if a["reward"]==1 else 0) + (1 if b["reward"]==1 else 0)] += 1
                equal_opening_actions += a["first"] == b["first"]
    rng = np.random.default_rng(7920)
    roster = rng.integers(8,size=(20000,8))
    delta = (points[1]-points[0]).mean(axis=(1,2))
    def latency(m):
        games = [r for r in rows if r["mode"]==m]
        # Exclude the first decision of each battle to omit process initialization.
        search_times = [x for r in games for x,w in zip(r["seconds"][1:],r["worlds"][1:]) if w>=2]
        opening = [r["seconds"][0] for r in games]
        return dict(median_searched_s=float(np.median(search_times)),p90_searched_s=float(np.quantile(search_times,.90)),
                    median_matched_opening_s=float(np.median(opening)), decisions=len(search_times))
    summary = dict(games_per_arm=64, outcomes={m:{k:sum(r["mode"]==m and r["reward"]==v for r in rows)
                 for k,v in (("wins",1),("draws",0),("losses",-1))} for m in modes},
                 score_delta=float(delta.mean()), paired_95_ci=np.quantile(delta[roster].mean(1),[.025,.975]).tolist(),
                 paired_wins=dict(zip(["neither","neural_only","heuristic_only","both"],flips)),
                 fixed_minus_original=float((points[0]-points[2]).mean()),
                 modes=list(modes),
                 per_seed={s:points[:,:,j,:].mean(axis=(1,2)).tolist() for j,s in enumerate(range(2,6))},
                 per_pair=points.mean(axis=(2,3)).T.tolist(),same_first_action=equal_opening_actions,
                 latency={m:latency(m) for m in modes},
                 simulated_commands={k:sum(r["continuation_counts"].get(k,0) for r in rows) for k in ("p1","p2")})
    (OUT/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    (OUT/"games.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    print(json.dumps(summary,indent=2))

if __name__ == "__main__":
    main()
