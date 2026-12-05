"""Compare two candidate submissions on a common public development panel."""
import argparse
import json
import re
from collections import defaultdict

import numpy as np
from mb_benchmark_v1 import OUT, ROOT, OPPONENTS, save

def member_tags(path):
    moves=set()
    abilities=set()
    for raw in (ROOT/path).read_text().splitlines():
        line=raw.strip().lower()
        value=lambda text: re.sub("[^a-z]","",text)
        if line.startswith("- "): moves.add(value(line[2:]))
        if line.startswith("ability:"): abilities.add(value(line.split(":",1)[1]))
    return [name for name,flag in {
        "rain":bool(abilities&{"drizzle"} or "raindance" in moves),
        "sun":bool(abilities&{"drought"} or "sunnyday" in moves),
        "sand":bool(abilities&{"sandstream"} or "sandstorm" in moves),
        "snow":bool(abilities&{"snowwarning"} or "snowscape" in moves),
        "Trick Room":"trickroom" in moves,"Tailwind":"tailwind" in moves,
        "redirection":bool(moves&{"followme","ragepowder"})}.items() if flag]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("baseline"); ap.add_argument("challenger")
    args=ap.parse_args()
    def load(slug):
        path=OUT/"scores"/(slug+".jsonl")
        rows=[json.loads(l) for l in path.read_text().splitlines()]
        by={(r["seed"],r["shift"],r["pair"],r["direction"],r["opponent"]):r for r in rows}
        assert len(rows)==len(by)
        return by
    a,b=load(args.baseline),load(args.challenger)
    assert a.keys()==b.keys()
    spec=json.loads((OUT/"development.json").read_text())
    tags={p.split("/")[-1].split(".")[0]:member_tags(p) for p in spec["a"]+spec["b"]}
    slices=defaultdict(list);pair=defaultdict(list)
    for key,r in a.items():
        t=b[key]
        assert all(r[k]==t[k] for k in ("sim","seat","own","foe","lineup","opp_lineup"))
        x,y=(r["reward"]+1)/2,(t["reward"]+1)/2
        pair[(r["shift"],r["pair"])].append(y-x)
        for group in [r["opponent"],"overall",*tags[r["foe"]]]:slices[group].append([x,y])
    scores={name:dict(games=len(v),base_points=float(np.sum(v,axis=0)[0]),new_points=float(np.sum(v,axis=0)[1])) for name,v in slices.items()}
    # Screen pairings are disjoint across roster pairs. In full panels each A and B
    # roster recurs, so independently resample the two pools' roster weights.
    rng=np.random.default_rng(7920)
    shifts={k[0] for k in pair}
    w=rng.multinomial(16,[1/16]*16,size=20000)
    w2=rng.multinomial(16,[1/16]*16,size=20000)
    arr=[]; weights=[]
    for (shift,i),v in sorted(pair.items()):
        arr.append(float(np.mean(v))); weights.append(w[:,i] if len(shifts)==1 else w[:,i]*w2[:,(i+shift)%16])
    weights=np.array(weights).T; valid=weights.sum(1)>0
    bootstrap=(weights[valid]@np.array(arr))/weights[valid].sum(1)
    ci=np.quantile(bootstrap,[.025,.975]).tolist()
    payload=dict(baseline=args.baseline,challenger=args.challenger,groups=scores,paired_delta=float(np.mean(arr)),paired_ci=ci,
                 opposing_sheet_tags=tags,comparisons=len(a))
    save(OUT/"scores"/(args.baseline+"--"+args.challenger+".json"),payload)
    print(json.dumps(payload,indent=2))

if __name__=="__main__":main()
