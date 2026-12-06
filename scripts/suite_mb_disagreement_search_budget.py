"""Match the total candidate/world budget across the panel in round-robin service order."""
from collections import Counter
from pathlib import Path

import numpy as np

import mb_disagreement_search_budget as s


def timeline(rows, records, order):
    events = []
    for position in range(max(len(r["audit"]["budget_requests"]) for r in records)):
        for i in order:
            costs = records[i]["audit"]["budget_requests"]
            if position<len(costs):
                events.append((int(i),costs[position][0]))
    cumulative = np.cumsum([e[1] for e in events],dtype=np.int64)
    return events, cumulative


def main(jobs=48):
    cfg=s.data.read(s.OUT/"inputs.json")
    rows=cfg["matrix"]
    arms=(s.BASE,s.TARGET)
    normal={a:[s.data.read(s.path(r,a)) for r in rows] for a in arms}
    order=np.random.default_rng(9128436).permutation(len(rows))
    schedules={a:timeline(rows,normal[a],order) for a in arms}
    common=int(max(set(schedules[arms[0]][1]) & set(schedules[arms[1]][1])))
    allocations={}
    tasks=[]
    for a in arms:
        events,totals=schedules[a]
        end=int(np.searchsorted(totals,common))
        assert totals[end]==common
        counts=Counter(i for i,_ in events[:end+1])
        entries=[]
        for i,r in enumerate(rows):
            j=counts[i]
            suffix="natural" if j==len(normal[a][i]["audit"]["budget_requests"]) else f"fund-{j}"
            entries.append(dict(index=r["index"],direction=r["direction"],suffix=suffix,count=j))
            if not s.path(r,a,suffix).exists():
                tasks.append((r,a,suffix,j))
        allocations[a]=entries
    s.league.write_locked(s.OUT/"suite-caps.json", dict(slots=common,allocations=allocations,
        hashes=s.study.h.j.manifest([Path(__file__),s.OUT/"suite-protocol.md",s.OUT/"inputs.json"])))
    s.study.s.old.exp.pool(s.game,tasks,jobs)
    use={}
    fixtures=[]
    for a in arms:
        use[a]=Counter()
    for i,r in enumerate(rows):
        gs=[]
        for a in arms:
            entry=allocations[a][i]
            g=s.data.read(s.path(r,a,entry["suffix"]))
            trace=g["audit"]["budget_requests"]
            assert trace==normal[a][i]["audit"]["budget_requests"][:entry["count"]]
            assert all(g[k]==normal[a][i][k] for k in (*r,"lineup","opp_lineup"))
            use[a].update(truncated=int(entry["suffix"]!="natural"), wins=int(g["score"]==1),
                          losses=int(g["score"]==0),draws=int(g["score"]==.5),
                          requested=sum(w[0] for w in trace),started=sum(w[1] for w in trace),
                          completed=sum(w[2] for w in trace),disputes=g["audit"]["disputes"])
            gs.append(g)
        fixtures.append(dict(**r,scores=[g["score"] for g in gs],digests=[g["digest"] for g in gs]))
    assert all(use[a]["requested"]==common for a in arms)
    stats=s.prior.critic.full.primary.ev.statistics(fixtures,arms,s.data.read(s.league.OUT/"weights.json")["weights"])
    s.league.write_locked(s.OUT/"suite.json",dict(**stats,work=use))
    e=stats["paired"][s.TARGET+"/"+s.BASE]
    md=["# Shared budget across 512 complete games","",
        f"A round-robin scheduler funded {common:,} candidate-world slots for each player. It offered each active game one decision per round. Funding ended at the last common slot total both players reached. Only costs entered this calculation.","",
        "| Player | W–D–L | Weighted score | Requested | Started | Completed | Games cut short of their natural search allocation |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for a,title in zip(arms,("Ordinary search","Targeted search"),strict=True):
        v=use[a]
        md.append(f"| {title} | {v['wins']}–{v['draws']}–{v['losses']} | {stats['scores'][a]:.2%} | {v['requested']:,} | {v['started']:,} | {v['completed']:,} | {v['truncated']} |")
    md+=["",f"Targeted minus ordinary search was {s.prior.critic.full.primary.ev.display(e)} percentage points (paired 95% interval). It improved {e['improved']} and worsened {e['worsened']} games.","",
         "[Exact per-game budgets and untruncated games](README.md) · [Scheduler](suite-protocol.md) · [Game allocations](suite-caps.json) · [Paired outcomes](suite.json)"]
    (s.OUT/"suite.md").write_text("\n".join(md)+"\n")
    print("\n".join(md[:10]),flush=True)


if __name__=="__main__":
    s.data.init()
    main()

