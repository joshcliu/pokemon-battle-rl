"""Describe repeatability and coordination on held-out native override branches."""
from pathlib import Path

import numpy as np

import mb_terminal_override as study

data,league,OUT,RUN = study.data,study.league,study.OUT,study.RUN


def main():
    fixtures = {r["index"]:r for r in data.read(OUT/"boards.json")}
    val = data.read(OUT/"validation.json")["rows"]
    records = []
    for row in val:
        f = fixtures[row["index"]]
        b = f["board"]
        y = np.array(row["paired"])
        d = y[:,1]-y[:,0]
        p,q = float(d[:4].mean()),float(d[4:].mean())
        records.append(dict(index=f["index"],seed=f["seed"],op=f["op"],own=f["own"],foe=f["foe"],
                            sim=f["sim"],lineup=f["lineup"],opp_lineup=f["opp_lineup"],
                            turn=b["turn"],orders=b["orders"],digest=b["digest"],gain=float(d.mean()),
                            original=y[:,0].tolist(),ppo=y[:,1].tolist(),same=int((d==0).sum()),
                            changes=sum(a!=z for a,z in zip(*b["actions"],strict=True)),first=p,second=q,
                            decisions=row["choices"]))
    lines = ["# What happened on PPO disagreements?","",
             "Each row below represents a different native game. Each original joint order and PPO alternative was run eight times from the identical pre-turn state. A strict repeat means the same order won more often in both groups of four independent simulator draws. Counts are descriptive and give each sampled board equal weight.","",
             "| Subset | Boards | All eight outcomes identical between orders | Same strict winner in both halves | Opposite strict winners | At least one tied half |",
             "|---|---:|---:|---:|---:|---:|"]
    for label,group in (("All disagreements",records),
                        ("One allied command changed",[r for r in records if r["changes"]==1]),
                        ("Both allied commands changed",[r for r in records if r["changes"]==2])):
        a = sum(r["first"]*r["second"]>0 for r in group)
        b = sum(r["first"]*r["second"]<0 for r in group)
        lines.append(f"| {label} | {len(group)} | {sum(r['same']==8 for r in group)} | {a} | {b} | {len(group)-a-b} |")
    lines+=["","Examples use the earliest locked fixture with a repeated strict win in each direction. The two blocks show PPO minus search in win-rate points. Wins out of eight use the fixed continuation after the first joint order.","",
            "| Our team / opposing team | Opponent and turn | Search order | PPO order | Search / PPO wins | First / second block | Transformer accepted PPO |",
            "|---|---|---|---|---:|---:|---|"]
    for side in (1,-1):
        r = next((r for r in records if side*r["first"]>0 and side*r["second"]>0),None)
        if r:
            lines.append(f"| {Path(r['own']).stem} / {Path(r['foe']).stem} | {r['op']}, turn {r['turn']} | {r['orders'][0]} | {r['orders'][1]} | {sum(r['original']):g} / {sum(r['ppo']):g} | {100*r['first']:+.0f} / {100*r['second']:+.0f} | {bool(r['decisions'][3])} |")
    lines+=["","[All sampled boards and exact per-draw pairs](repeatability.json) · [Full-game comparison](README.md)"]
    (OUT/"repeatability.md").write_text("\n".join(lines)+"\n")
    league.write_locked(OUT/"repeatability.json",records)
    print("\n".join(lines),flush=True)


if __name__=="__main__":main()

